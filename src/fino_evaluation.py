"""按照固定清单划分数据集为train/eval；
对成功/失败二分类结果计算F1+Precision+Recall+混淆矩阵，完成评估"""

import numpy as np


CLASS_NAMES = ("success", "failure")


def sample_key(action, bag_no):
    return f"{action}/{int(bag_no)}"


def split_indices_from_manifest(records, manifest):
    """把文件样本名转换为运行时的行索引"""

    index_by_key = {}
    for index, record in enumerate(records):
        key = sample_key(record["action"], record["bag_no"])
        #key不准重复
        if key in index_by_key:
            raise ValueError(f"Duplicate sample key in records: {key}")
        index_by_key[key] = index

    train_keys = manifest.get("train", [])
    evaluation_keys = manifest.get("evaluation", [])
    manifest_keys = train_keys + evaluation_keys

    #manifest不准重复
    #manifest必须恰好覆盖当前数据集全部样本
    if len(manifest_keys) != len(set(manifest_keys)):
        raise ValueError("Split manifest contains duplicate sample keys")
    if set(manifest_keys) != set(index_by_key):
        missing = sorted(set(index_by_key) - set(manifest_keys))
        unexpected = sorted(set(manifest_keys) - set(index_by_key))
        raise ValueError(
            f"Split manifest does not match dataset; missing={missing}, unexpected={unexpected}"
        )

    #train+eval的索引
    return (
        [index_by_key[key] for key in train_keys],
        [index_by_key[key] for key in evaluation_keys],
    )


def _class_metrics(confusion_matrix, label):
    """
    TP:true_positive：真实该类，预测该类
    FP:false_positive：真实不是该类，预测该类
    FN:fase_negative：真实不是该类，预测不是该类
    support：真实该类的样本"""

    true_positive = int(confusion_matrix[label, label])
    false_positive = int(confusion_matrix[:, label].sum() - true_positive)
    false_negative = int(confusion_matrix[label, :].sum() - true_positive)
    support = int(confusion_matrix[label, :].sum())

    """
    Precision=TP/(TP+FP)
    Recall=TP/(TP+FN) 尤其值得注意！相当于：正确识别的fail数 / 全部真实fail数
    F1=2*Precision*Recall/(Precison+Recall)
    """
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": support}


def binary_classification_metrics(labels, predictions):
    """计算二分类任务评估指标，返回metrics字典，
    包含每个类的Precision、Recall、F1和Support数，以及加权平均值和混淆矩阵。"""
    
    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    if labels.ndim != 1 or predictions.ndim != 1 or labels.shape != predictions.shape:
        raise ValueError("labels and predictions must be one-dimensional arrays of equal length")
    if labels.size == 0:
        raise ValueError("labels and predictions cannot be empty")
    if not np.isin(labels, [0, 1]).all() or not np.isin(predictions, [0, 1]).all():
        raise ValueError("labels and predictions must only contain 0 (success) or 1 (failure)")

    confusion_matrix = np.zeros((2, 2), dtype=int)
    for label, prediction in zip(labels, predictions):
        confusion_matrix[label, prediction] += 1

    class_metrics = {
        name: _class_metrics(confusion_matrix, label)
        for label, name in enumerate(CLASS_NAMES)
    }
    total_support = labels.size
    weighted = {
        metric: sum(class_metrics[name][metric] * class_metrics[name]["support"] for name in CLASS_NAMES)
        / total_support
        for metric in ("precision", "recall", "f1")
    }
    return {
        "classes": class_metrics,
        "weighted": weighted,
        "confusion_matrix": confusion_matrix.tolist(),
    }


def format_binary_metrics(split_name, epoch, loss, metrics):
    """把binary classification的metrics格式化为可读字符串，
    包含每个类的Precision、Recall、F1和Support数，以及加权平均值和混淆矩阵。
    例如：
    [Train] Epoch 1, Loss: 0.4231, Weighted Precision: 0.8500, Recall: 0.8400, F1: 0.8450
    Success - Precision: 0.8800, Recall: 0.9000, F1: 0.8900, Support: 20
    Failure - Precision: 0.8200, Recall: 0.7800, F1: 0.8000, Support: 15
    Confusion matrix [true rows: success, failure; predicted columns: success, failure]: [[18, 2], [3, 12]]
    
    先看weighted F1，接着看Failure的recall指标，最后看混淆矩阵，以及是否过拟合
    """

    success = metrics["classes"]["success"]
    failure = metrics["classes"]["failure"]
    weighted = metrics["weighted"]
    matrix = metrics["confusion_matrix"]
    return (
        f"[{split_name}] Epoch {epoch}, Loss: {loss:.4f}, "
        f"Weighted Precision: {weighted['precision']:.4f}, "
        f"Recall: {weighted['recall']:.4f}, F1: {weighted['f1']:.4f}\n"
        f"  Success - Precision: {success['precision']:.4f}, Recall: {success['recall']:.4f}, "
        f"F1: {success['f1']:.4f}, Support: {success['support']}\n"
        f"  Failure - Precision: {failure['precision']:.4f}, Recall: {failure['recall']:.4f}, "
        f"F1: {failure['f1']:.4f}, Support: {failure['support']}\n"
        f"  Confusion matrix [true rows: success, failure; predicted columns: success, failure]: {matrix}"
    )


def split_training_validation(records, train_indices, validation_ratio=0.2, seed=42):
    """Stratify complete operations by label within the original training split."""
    import random
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be between zero and one")
    rng = random.Random(seed)
    training, validation = [], []
    for label in (0, 1):
        indices = [i for i in train_indices if int(records[i]["bag_label"]) == label]
        if len(indices) < 2:
            raise ValueError("Each label needs at least two training operations")
        rng.shuffle(indices)
        count = max(1, min(len(indices) - 1, round(len(indices) * validation_ratio)))
        validation.extend(indices[:count])
        training.extend(indices[count:])
    return sorted(training), sorted(validation)
