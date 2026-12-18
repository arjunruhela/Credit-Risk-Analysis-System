from abc import ABC, abstractmethod
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from src.config import DATABASE_URL

Base = declarative_base()

class DatabaseInterface(ABC):
    """Abstract base class to support different database backends (SQLite, MongoDB, etc.)"""

    @abstractmethod
    def save_applicant(self, applicant_data):
        pass

    @abstractmethod
    def save_prediction(self, prediction_data):
        pass

    @abstractmethod
    def get_history(self, filters=None):
        pass

class SQLiteDatabase(DatabaseInterface):
    """SQLite implementation using SQLAlchemy."""

    def __init__(self):
        self.engine = create_engine(DATABASE_URL)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

    def save_applicant(self, applicant_data):
        session = self.Session()
        try:
            new_applicant = Applicant(**applicant_data)
            session.add(new_applicant)
            session.commit()
            return new_applicant.id
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    def save_prediction(self, prediction_data):
        session = self.Session()
        try:
            new_pred = Prediction(**prediction_data)
            session.add(new_pred)
            session.commit()
            return new_pred.id
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    def get_history(self, filters=None):
        session = self.Session()
        query = session.query(Prediction).join(Applicant)
        if filters:
            for key, value in filters.items():
                if hasattr(Prediction, key):
                    query = query.filter(getattr(Prediction, key) == value)

        results = query.all()
        session.close()
        return results
