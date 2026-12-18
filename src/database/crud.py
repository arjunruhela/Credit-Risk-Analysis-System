from src.database.database import SQLiteDatabase
from src.database.models import Applicant, Prediction, ModelRun

db = SQLiteDatabase()

def create_applicant(data):
    return db.save_applicant(data)

def create_prediction(data):
    return db.save_prediction(data)

def get_all_predictions():
    return db.get_history()

def save_model_metrics(metrics_dict):
    session = db.Session()
    try:
        for model_name, m in metrics_dict.items():
            run = ModelRun(
                model_name=model_name,
                accuracy=m['accuracy'],
                precision=m['precision'],
                recall=m['recall'],
                f1_score=m['f1'],
                roc_auc=m['roc_auc']
            )
            session.add(run)
        session.commit()
    except Exception as e:
        session.rollback()
        raise e
    finally:
        session.close()
