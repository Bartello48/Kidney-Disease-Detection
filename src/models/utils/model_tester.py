from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tqdm import tqdm
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import roc_curve, auc
from matplotlib import pyplot as plt

from src.models.base_model import BaseModel
from src.models.utils import ModelStorage, EvaluationMetric
from src.data.kits23 import get_data_loaders


class ModelTester:
    @staticmethod
    def _run_prediction(
        model: BaseModel,
        device: torch.device,
        test_data: DataLoader,
        criterion=None
    ) -> list:
        calculate_loss = (criterion is not None)
        running_loss = 0.0

        model.to(device)
        if calculate_loss:
            criterion.to(device)
        model.eval()

        results = []

        with torch.no_grad():
            for images, labels in tqdm(test_data, 'test model'):
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)

                if calculate_loss:
                    loss = criterion(outputs, labels)
                    running_loss += loss.item() * images.size(0)

                for output, label in zip(outputs, labels, strict=True):
                    results.append((output, label))

        if calculate_loss:
            loss = running_loss / len(test_data.dataset)
            return (loss, results)
        else:
            return (None, results)

    @staticmethod
    def _get_results(
        prediction: tuple[float, list],
        device: torch.device,
        threshold_cancer: float,
        threshold_cyst: float
    ) -> EvaluationMetric:
        loss, results = prediction
        predictions = torch.stack([p for p, _ in results])
        predictions = torch.sigmoid(predictions)
        labels = torch.stack([y for _, y in results])

        thresholds = torch.tensor(
            [threshold_cancer, threshold_cyst],
            device=device,
        )

        predicted = predictions > thresholds

        tp = ((predicted == 1) & (labels == 1)).sum(dim=0)
        tn = ((predicted == 0) & (labels == 0)).sum(dim=0)
        fp = ((predicted == 1) & (labels == 0)).sum(dim=0)
        fn = ((predicted == 0) & (labels == 1)).sum(dim=0)

        if loss is not None:
            evaluation = EvaluationMetric(
                tp, fn, fp, tn,
                threshold_cancer,
                threshold_cyst,
                loss=loss
            )
        else:
            evaluation = EvaluationMetric(
                tp, fn, fp, tn,
                threshold_cancer,
                threshold_cyst
            )
        return evaluation

    @staticmethod
    def test_model(
        model: BaseModel,
        model_type: str,
        test_data: DataLoader,
        device=None,
        criterion=None,
        threshold_cancer: float = 0.5,
        threshold_cyst: float = 0.5,
        log: bool = True,
        plot_curves: bool = False,
        save_name: str = None
    ) -> EvaluationMetric:
        if device is None:
            device = torch.device("cuda:0" if torch.cuda.is_available() else 'cpu')
        results = ModelTester._run_prediction(
            model,
            device,
            test_data,
            criterion=criterion
        )

        evaluation = ModelTester._get_results(
            results,
            device,
            threshold_cancer,
            threshold_cyst
        )

        if plot_curves:
            best_threshold_cancer, best_threshold_cyst = ModelTester._plot_pr_roc(
                results[1],
                ModelStorage.get_save_path(save_name),
                model_type,
                log=log
            )
            evaluation.best_cyst_threshold = best_threshold_cyst
            evaluation.best_cancer_threshold = best_threshold_cancer

        if log:
            evaluation.print_results()
        return evaluation

    @staticmethod
    def test_model_memory(
        save_name: str,
        model_type: str,
        threshold_cancer: float = 0.5,
        threshold_cyst: float = 0.5,
        log: bool = True,
        plot_curves: bool = False
    ) -> EvaluationMetric:
        model = ModelStorage.load_model(save_name, model_type)
        config = ModelStorage.load_config(save_name)
        _, _, test_loader = get_data_loaders(
            config.dataset,
            slices=config.slices,
            get_test_loader=True, test_batch_size=config.test_batch_size
        )

        return ModelTester.test_model(
            model,
            model_type,
            test_data=test_loader,
            threshold_cancer=threshold_cancer,
            threshold_cyst=threshold_cyst,
            log=log,
            plot_curves=plot_curves,
            save_name=save_name
        )

    @staticmethod
    def _get_image_save_path(save_path: Path, suffix: str) -> Path:
        save_path = save_path / 'images'
        save_path.mkdir(parents=True, exist_ok=True)

        path = save_path / f'{suffix}.png'
        if path.exists():
            counter = 1
            while (save_path / f'{suffix}_{counter}.png').exists():
                counter += 1
            return (save_path / f'{suffix}_{counter}.png')
        return path

    @staticmethod
    def get_best_thresholds(
        save_name: str,
        model_type: str
    ) -> tuple[float, float]:
        model = ModelStorage.load_model(save_name, model_type)
        config = ModelStorage.load_config(save_name)
        _, validation_loader, _ = get_data_loaders(
            config.dataset,
            slices=config.slices,
            get_validation_loader=True, validation_batch_size=config.test_batch_size
        )
        device = torch.device("cuda:0" if torch.cuda.is_available() else 'cpu')

        results = ModelTester._run_prediction(
            model,
            device,
            validation_loader,
            criterion=None  # we dont need to calculate loss
        )

        return ModelTester._plot_pr_roc(
            results[1],
            None,
            model_type=model_type,
            log=False,
            plot=False
        )

    @staticmethod
    def _plot_pr_roc(
        results: list,
        save_path: Path,
        model_type: str,
        log: bool = True,
        plot: bool = True
    ) -> tuple[float, float]:  # ABSOLUTE SAVE PATH
        predictions = torch.stack([p for p, _ in results])
        predictions = torch.sigmoid(predictions).cpu().numpy()
        labels = torch.stack([y for _, y in results]).cpu().numpy()

        best_threshold_cancer = None
        best_threshold_cyst = None

        for class_idx, class_name in enumerate(["cancer", "cyst"]):
            y_score = predictions[:, class_idx]
            y_true = labels[:, class_idx]

            # PR
            precision, recall, _ = precision_recall_curve(
                y_true,
                y_score,
            )

            pr_auc = auc(recall, precision)
            if plot:
                plt.plot(
                    recall,
                    precision,
                    label=f"{class_name}, AUC={pr_auc:.3}"
                )
                plt.xlabel("Recall")
                plt.ylabel("Precission")
                plt.title(f"{model_type} model: Precision-Recall Curve")
                plt.legend()
                plt.grid()
                path = ModelTester._get_image_save_path(
                    save_path,
                    f"{model_type}_model_{class_name}_pr-auc"
                )
                plt.savefig(path)
                plt.close()

            # ROC
            fpr, tpr, thresholds = roc_curve(
                y_true,
                y_score,
            )

            roc_auc = auc(fpr, tpr)

            # Youden's J statistic
            j = tpr - fpr
            best_idx = j.argmax()
            best_threshold = thresholds[best_idx]
            if plot:
                plt.plot(
                    fpr,
                    tpr,
                    label=f"{class_name}, AUC={roc_auc:.3}, "
                    f"best threshold={best_threshold:.4}"
                )
                plt.xlabel("False Positive Rate")
                plt.ylabel("True Positive Rate")
                plt.title(f"{model_type} model: ROC Curve")
                plt.legend()
                plt.grid()
                path = ModelTester._get_image_save_path(
                    save_path,
                    f"{model_type}_model_{class_name}_roc"
                )
                plt.savefig(path)
                plt.close()

            if log:
                print(
                    f"{class_name}: "
                    f"PR AUC={pr_auc:.4f}, "
                    f"ROC AUC={roc_auc:.4f}"
                )

            match class_name:
                case 'cancer':
                    best_threshold_cancer = best_threshold
                case 'cyst':
                    best_threshold_cyst = best_threshold
                case _:
                    raise ValueError(f'class {class_name} not specified for this model')

        if best_threshold_cancer is None:
            best_threshold_cancer = -1
        if best_threshold_cyst is None:
            best_threshold_cyst = -1

        return best_threshold_cancer, best_threshold_cyst
