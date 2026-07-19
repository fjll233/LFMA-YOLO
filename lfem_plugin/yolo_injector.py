"""
YOLO 模型 LFEM 注入器 — 将 LFEM_v6_WeakDynamic 注册到 YOLO 模型的任意层后

提供三种使用方式:
    1. create_lfem_model_class() — 创建新的模型子类（推荐训练用）
    2. inject_lfem_into_model()  — 对已有模型实例进行后置注入（推理/部署用）
    3. lfem_model_train()        — 一键训练入口

用法示例:
    === 方式 1: 创建新类 ===
    from ultralytics.models.yolo.segment import SegmentationModel
    from lfem_plugin import create_lfem_model_class

    MyModel = create_lfem_model_class(SegmentationModel, insert_after=(1,))
    model = MyModel(cfg="yolo11n-seg.yaml", nc=2)

    === 方式 2: 后置注入 ===
    from ultralytics import YOLO
    from lfem_plugin import inject_lfem_into_model

    model = YOLO("yolov8n-seg.pt")
    inject_lfem_into_model(model.model, insert_after=(1,))

    === 方式 3: 一键训练 ===
    from lfem_plugin import lfem_model_train
    lfem_model_train(
        model_class=SegmentationModel,
        insert_after=(1,),
        overrides={...},
    )
"""

from copy import copy

import torch
import torch.nn as nn

from .lfem_v6 import LFEM_v6_WeakDynamic


def infer_layer_channels(model: nn.Module, layer_idx: int, ch: int = 3) -> int:
    """前向传播推理指定层的输出通道数。"""
    save_set = set(model.save) if hasattr(model, "save") else set()
    with torch.no_grad():
        x = torch.zeros(1, ch, 64, 64)
        y = []
        for module in model:
            if module.f != -1:
                x = (
                    y[module.f]
                    if isinstance(module.f, int)
                    else [x if j == -1 else y[j] for j in module.f]
                )
            x = module(x)
            y.append(x if module.i in save_set else None)
            if module.i == layer_idx:
                return int(x.shape[1])
    raise ValueError(f"Cannot infer output channels for layer {layer_idx}.")


def create_lfem_model_class(base_model_class, insert_after=(1,), lfem_kwargs=None):
    """
    创建一个新的模型子类，在指定层后插入 LFEM_v6_WeakDynamic 模块。

    Args:
        base_model_class: YOLO 模型基类 (如 SegmentationModel, DetectionModel 等)
        insert_after: 要在哪些层之后插入 LFEM (如 (1,) 表示 backbone 第 1 层后)
        lfem_kwargs: 传递给 LFEM_v6_WeakDynamic 的额外参数

    Returns:
        一个新的模型类，继承自 base_model_class，自动注入 LFEM 模块

    用法:
        InjectedSegModel = create_lfem_model_class(SegmentationModel, insert_after=(1, 2))
        model = InjectedSegModel(cfg="yolo11n-seg.yaml", nc=2)
    """
    if lfem_kwargs is None:
        lfem_kwargs = {}

    class _LFEMInjectedModel(base_model_class):

        def __init__(self, cfg="yolo11n-seg.yaml", ch=3, nc=None, verbose=True):
            object.__setattr__(self, "_lfem_insert_after", ())
            object.__setattr__(self, "_lfem_blocks", None)
            super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
            self._lfem_insert_after = insert_after
            self._lfem_blocks = nn.ModuleDict()
            for idx in self._lfem_insert_after:
                out_channels = infer_layer_channels(self.model, idx, ch)
                self._lfem_blocks[str(idx)] = LFEM_v6_WeakDynamic(
                    in_channels=out_channels, **lfem_kwargs
                )

        def _predict_once(self, x, profile=False, visualize=False, embed=None):
            y, dt, embeddings = [], [], []
            embed = frozenset(embed) if embed is not None else {-1}
            max_idx = max(embed)
            for module in self.model:
                if module.f != -1:
                    x = (
                        y[module.f]
                        if isinstance(module.f, int)
                        else [x if j == -1 else y[j] for j in module.f]
                    )
                if profile:
                    self._profile_one_layer(module, x, dt)
                x = module(x)
                if (
                    isinstance(x, torch.Tensor)
                    and self._lfem_blocks is not None
                    and module.i in self._lfem_insert_after
                ):
                    x = self._lfem_blocks[str(module.i)](x)
                y.append(x if module.i in self.save else None)
                if visualize:
                    from ultralytics.utils.plotting import feature_visualization
                    feature_visualization(x, module.type, module.i, save_dir=visualize)
                if module.i in embed:
                    pooled = (
                        torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
                        .squeeze(-1)
                        .squeeze(-1)
                    )
                    embeddings.append(pooled)
                    if module.i == max_idx:
                        return torch.unbind(torch.cat(embeddings, 1), dim=0)
            return x

    class_name = f"LFEM_{base_model_class.__name__}"
    _LFEMInjectedModel.__name__ = class_name
    _LFEMInjectedModel.__qualname__ = class_name

    # 注册到模块命名空间，使 pickle 能够通过 lfem_plugin.yolo_injector.{class_name} 找到该类
    import sys
    _module = sys.modules[__name__]
    setattr(_module, class_name, _LFEMInjectedModel)

    return _LFEMInjectedModel


class LFEMInjectedModel:
    """
    Mixin 类，用于便捷创建带有 LFEM 注入的 YOLO 模型。

    用法:
        from ultralytics.models.yolo.segment import SegmentationModel

        class MySegModel(LFEMInjectedModel, SegmentationModel):
            pass

        # 实例化时指定插入位置
        model = MySegModel(insert_after=(1,), cfg="yolo11n-seg.yaml", nc=2)
    """

    def __init__(self, insert_after=(1,), lfem_kwargs=None, **kwargs):
        self._lfem_insert_after = ()
        self._lfem_blocks = None
        super().__init__(**kwargs)
        self._lfem_insert_after = insert_after
        self._lfem_blocks = nn.ModuleDict()
        if lfem_kwargs is None:
            lfem_kwargs = {}
        ch = kwargs.get("ch", 3)
        for idx in self._lfem_insert_after:
            out_channels = infer_layer_channels(self.model, idx, ch)
            self._lfem_blocks[str(idx)] = LFEM_v6_WeakDynamic(
                in_channels=out_channels, **lfem_kwargs
            )

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        y, dt, embeddings = [], [], []
        embed = frozenset(embed) if embed is not None else {-1}
        max_idx = max(embed)
        for module in self.model:
            if module.f != -1:
                x = (
                    y[module.f]
                    if isinstance(module.f, int)
                    else [x if j == -1 else y[j] for j in module.f]
                )
            if profile:
                self._profile_one_layer(module, x, dt)
            x = module(x)
            if (
                isinstance(x, torch.Tensor)
                and self._lfem_blocks is not None
                and module.i in self._lfem_insert_after
            ):
                x = self._lfem_blocks[str(module.i)](x)
            y.append(x if module.i in self.save else None)
            if visualize:
                from ultralytics.utils.plotting import feature_visualization
                feature_visualization(x, module.type, module.i, save_dir=visualize)
            if module.i in embed:
                pooled = (
                    torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
                    .squeeze(-1)
                    .squeeze(-1)
                )
                embeddings.append(pooled)
                if module.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x


def inject_lfem_into_model(model, insert_after=(1,), lfem_kwargs=None):
    """
    对已经创建的 YOLO 模型实例进行后置 LFEM 注入 (monkey-patch _predict_once)。

    Args:
        model: YOLO 模型实例 (model.model)
        insert_after: 要在哪些层之后插入 LFEM
        lfem_kwargs: 传递给 LFEM_v6_WeakDynamic 的额外参数

    返回:
        model 自身（已修改）

    用法:
        from ultralytics import YOLO
        model = YOLO("yolov8n-seg.pt")
        inject_lfem_into_model(model.model, insert_after=(1,))
    """
    if lfem_kwargs is None:
        lfem_kwargs = {}

    ch = 3
    lfem_blocks = nn.ModuleDict()
    for idx in insert_after:
        out_channels = infer_layer_channels(model.model, idx, ch)
        lfem_blocks[str(idx)] = LFEM_v6_WeakDynamic(
            in_channels=out_channels, **lfem_kwargs
        )

    original_predict_once = model._predict_once

    def _patched_predict_once(self, x, profile=False, visualize=False, embed=None):
        y, dt, embeddings = [], [], []
        embed_set = frozenset(embed) if embed is not None else {-1}
        max_idx = max(embed_set)
        for module in self.model:
            if module.f != -1:
                x = (
                    y[module.f]
                    if isinstance(module.f, int)
                    else [x if j == -1 else y[j] for j in module.f]
                )
            if profile:
                self._profile_one_layer(module, x, dt)
            x = module(x)
            if (
                isinstance(x, torch.Tensor)
                and module.i in insert_after
            ):
                x = lfem_blocks[str(module.i)](x)
            y.append(x if module.i in self.save else None)
            if visualize:
                from ultralytics.utils.plotting import feature_visualization
                feature_visualization(x, module.type, module.i, save_dir=visualize)
            if module.i in embed_set:
                pooled = (
                    torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
                    .squeeze(-1)
                    .squeeze(-1)
                )
                embeddings.append(pooled)
                if module.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x

    model._predict_once = _patched_predict_once.__get__(model, type(model))
    model._lfem_blocks = lfem_blocks
    model._lfem_insert_after = insert_after

    return model


def count_module_params(model) -> int:
    """统计 LFEM 模块的参数量。"""
    if hasattr(model, "_lfem_blocks") and model._lfem_blocks is not None:
        return sum(p.numel() for p in model._lfem_blocks.parameters())
    return 0


def lfem_model_train(
    model_class,
    insert_after=(1,),
    lfem_kwargs=None,
    trainer_class=None,
    overrides=None,
):
    """
    一键创建 LFEM 注入模型并训练。

    Args:
        model_class: YOLO 模型基类 (如 SegmentationModel)
        insert_after: LFEM 插入层位置
        lfem_kwargs: LFEM 模块参数
        trainer_class: 训练器类 (如 SegmentationTrainer)，默认自动推导
        overrides: 训练超参数字典

    返回:
        训练好的 trainer 实例

    用法:
        from ultralytics.models.yolo.segment import SegmentationModel, SegmentationTrainer

        lfem_model_train(
            model_class=SegmentationModel,
            insert_after=(1,),
            trainer_class=SegmentationTrainer,
            overrides={
                "model": "yolov8n-seg.pt",
                "data": "data.yaml",
                "epochs": 100,
                "batch": 16,
            },
        )
    """
    if lfem_kwargs is None:
        lfem_kwargs = {}
    if overrides is None:
        overrides = {}

    InjectedModel = create_lfem_model_class(
        model_class, insert_after=insert_after, lfem_kwargs=lfem_kwargs
    )

    if trainer_class is not None:

        class _InjectedTrainer(trainer_class):
            def get_model(self, cfg=None, weights=None, verbose=True):
                model = InjectedModel(
                    cfg=cfg,
                    nc=self.data["nc"],
                    ch=self.data["channels"],
                    verbose=verbose,
                )
                if weights:
                    model.load(weights)
                return model

        _InjectedTrainer.__name__ = f"LFEM_{trainer_class.__name__}"
        trainer = _InjectedTrainer(overrides=overrides)
    else:
        raise ValueError("trainer_class must be provided.")

    trainer.train()
    return trainer
