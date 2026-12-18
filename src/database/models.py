from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from datetime import datetime
from src.database.database import Base

class Applicant(Base):
    __tablename__ = 'applicants'

    id = Column(Integer, primary_key=True, autoincrement=True)
    applicant_id = Column(String, unique=True, nullable=False)
    age = Column(Integer)
    gender = Column(String)
    annual_income = Column(Float)
    employment_type = Column(String)
    credit_score = Column(Integer)
    loan_amount = Column(Float)
    prediction_id = relationship("Prediction", back_populates="applicant", uselist=False)

class Prediction(Base):
    __tablename__ = 'predictions'

    id = Column(Integer, primary_key=True, autoincrement=True)
    applicant_id = Column(String, ForeignKey('applicants.applicant_id'))
    model_name = Column(String)
    predicted_risk = Column(String)
    low_probability = Column(Float)
    medium_probability = Column(Float)
    high_probability = Column(Float)
    risk_score = Column(Float)
    prediction_timestamp = Column(DateTime, default=datetime.utcnow)

    applicant = relationship("Applicant", back_populates="prediction", primaryjoin="Prediction.applicant_id == Applicant.applicant_id")

class ModelRun(Base):
    __tablename__ = 'model_runs'

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String)
    accuracy = Column(Float)
    precision = Column(Float)
    recall = Column(Float)
    f1_score = Column(Float)
    roc_auc = Column(Float)
    training_timestamp = Column(DateTime, default=datetime.utcnow)
