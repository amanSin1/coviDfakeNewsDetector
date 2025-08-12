# 🕵️ Fake News Detection Platform

## Table of Contents
1.  [Project Overview](#1-project-overview)
2.  [Features](#2-features)
3.  [Tech Stack](#3-tech-stack)
4.  [Project Structure](#4-project-structure)
5.  [Setup and Installation](#5-setup-and-installation)
    *   [Prerequisites](#prerequisites)
    *   [Cloning the Repository](#cloning-the-repository)
    *   [Backend Setup (Django)](#backend-setup-django)
    *   [ML Service Setup (Flask)](#ml-service-setup-flask)
    *   [Running the Application](#running-the-application)
6.  [Usage](#6-usage)
7.  [API Endpoints](#7-api-endpoints)
8.  [Challenges & Learnings](#8-challenges--learnings)
9.  [Future Enhancements](#9-future-enhancements)
10. [License](#10-license)
11. [Contact](#11-contact)

---

## 1. Project Overview
COVID-19 Fake News Detection API 🦠📰
A machine learning-powered REST API that detects fake news related to COVID-19 using advanced NLP techniques and ensemble modeling. Built with Flask, scikit-learn, and optimized for real-world deployment.

## 2. Features

*   **User Authentication:** Secure registration, login, and logout functionality.
*   **News Article Analysis:** Submit text content of news articles for real-time fake news prediction using a machine learning model.
*   **Prediction Confidence:** Each analysis provides a confidence score indicating the model's certainty.
*   **Analysis History:** Logged-in users can view their past analysis submissions and results.
*   **User Statistics:** Track total analyses, and counts of fake and real detections.
*   **System Health Check:** Monitor the status of both the Django backend and the ML service.
*   **Responsive UI:** A clean, modern, and responsive user interface built with plain HTML, CSS, and JavaScript.
🚀 Features
Smart Dataset Discovery: Automatically processes CSV and Excel files
Advanced Text Processing: COVID-19 specific preprocessing with stemming and n-gram analysis
Ensemble Model: Combines Logistic Regression and Random Forest for better accuracy
COVID-19 Specialized: Detects medical, conspiracy, and misinformation terms
Production Ready: CORS enabled, error handling, model persistence
Confidence Scoring: Provides prediction confidence and recommendations
Multi-format Support: Works with CSV, XLSX, and XLS files

📊 Model Performance

Accuracy: 74.6% on test set
Cross-validation: 75.97% ± 3.98%
Training Data: 2,695+ samples
Feature Engineering: TF-IDF with 1-3 grams (15,000 features)
Balanced Dataset: Handles both fake and real news effectively
## 3. Tech Stack

The project is built with a decoupled architecture, utilizing different technologies for each component:

*   **Frontend:**
    *   `HTML5`: Structure of the web page.
    *   `CSS3`: Styling and layout.
    *   `JavaScript (Vanilla JS)`: Client-side logic for user interactions and API calls.
*   **Backend (API & User Management):**
    *   `Python 3.x`
    *   `Django`: Web framework for building robust APIs and handling user authentication, session management, and data persistence.
    *   `SQLite`: Default database for Django (lightweight and easy for development).
    *   `Requests`: Python library for making HTTP requests to the ML service.
*   **ML Service (Fake News Detection Model):**
    *   `Python 3.x`
    *   `Flask`: Lightweight web framework for exposing the ML model as a RESTful API.
    *   `Scikit-learn (sklearn)`: Machine learning library for:
        *   `TfidfVectorizer`: Text feature extraction (converting text to numerical vectors).
        *   `LogisticRegression`: The classification algorithm used for prediction.
    *   `NLTK (Natural Language Toolkit)`: For text preprocessing (stopwords, stemming).
    *   `Pandas`: Data manipulation for loading and preparing the dataset.
    *   `NumPy`: Numerical computing.
    *   `Pickle`: For serializing and deserializing the trained ML model and vectorizer.
*   **Database:**
    *   `SQLite`: Used by the Django backend for user data and analysis history.
Running the Application
You will need two separate terminal windows to run the backend and ML service concurrently.

1.Start the ML Service:
In a terminal, navigate to fake-news-detector/ml-service/.
Activate its virtual environment.
run : python app.py
Confirm it starts on http://127.0.0.1:5000 and either loads a model or trains a new one.
2.Start the Django Backend:
In a second terminal, navigate to fake-news-detector/django-backend/.
Activate its virtual environment.
Run: python manage.py runserver 8080
Confirm it starts on http://127.0.0.1:8080.
Access the Frontend: Open your web browser and navigate to: http://localhost:8080/




