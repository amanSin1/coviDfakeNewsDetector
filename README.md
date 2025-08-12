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

This project is an AI-powered Fake News Detection Platform designed to combat misinformation by analyzing news article text and predicting whether it's "fake" or "real." Users can submit articles, view their analysis history, and track personal statistics.

Initially conceived with a Java backend, the project pivoted to a Python-based Django backend due to development complexities and tight deadlines, while retaining a separate Python ML microservice. The frontend is a simple HTML/CSS/JavaScript single-page application.

## 2. Features

*   **User Authentication:** Secure registration, login, and logout functionality.
*   **News Article Analysis:** Submit text content of news articles for real-time fake news prediction using a machine learning model.
*   **Prediction Confidence:** Each analysis provides a confidence score indicating the model's certainty.
*   **Analysis History:** Logged-in users can view their past analysis submissions and results.
*   **User Statistics:** Track total analyses, and counts of fake and real detections.
*   **System Health Check:** Monitor the status of both the Django backend and the ML service.
*   **Responsive UI:** A clean, modern, and responsive user interface built with plain HTML, CSS, and JavaScript.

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


