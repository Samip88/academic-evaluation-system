# Academic Evaluation System

This repository contains my **major project for the Bachelor of Science in Computer Science and Information Technology (BSc CSIT)**. The project is a web-based **student evaluation and prediction system** that uses machine learning to predict whether a student is likely to:

- `Dropout`
- `Enrolled`
- `Graduate`

The application combines a Django-based web system with machine learning concepts to support academic evaluation using student-related demographic, educational, and socioeconomic attributes.

## Project Overview

The main goal of this project is to build a system where student data can be entered through a web interface and then analyzed by a trained prediction model. The system produces a classification result that helps estimate a student's academic outcome.

This project was designed to demonstrate both:

- software engineering and web application development
- applied machine learning for real-world prediction problems

## Main Features

- Student registration and login
- Authenticated form-based data entry
- Student profile storage using Django ORM
- Prediction of academic outcome from submitted data
- Web interface for viewing saved prediction results
- Included training script for generating a machine learning model
- Docker support for easier local setup and deployment

## Algorithms Used

### 1. Decision Tree

The repository includes a custom implementation of a **Decision Tree** in `student_evaluation/DecisionTree.py`. This algorithm works by recursively splitting data based on the best feature and threshold.

Concepts used in this implementation include:

- entropy
- information gain
- recursive tree construction
- stopping criteria such as maximum depth and minimum sample split

### 2. Random Forest

The repository also includes a custom implementation of **Random Forest** in `student_evaluation/RandomForest.py`. Random Forest improves prediction stability by combining multiple decision trees.

Principles used here include:

- ensemble learning
- bagging (bootstrap aggregation)
- bootstrap sampling
- majority voting across multiple trees
- feature randomness for stronger generalization

### 3. Supervised Classification

This project is based on **supervised machine learning**. The model is trained using labeled historical data where the target outcome is one of:

- `Dropout`
- `Enrolled`
- `Graduate`

## Machine Learning Principles Applied

- **Classification**: the system predicts one category from multiple possible outcomes
- **Feature-based prediction**: student attributes are used as model inputs
- **Train/test split**: the training script separates data for learning and evaluation
- **Model persistence**: the trained model is saved and reused for web predictions
- **Prediction pipeline**: input data is collected, transformed into features, and passed into the saved model

The training script is located at `student_evaluation/TrainTest.py`.

## Frameworks, Libraries, and Technologies Used

### Backend

- **Django 4.1** for the web framework
- **Django ORM** for database interaction
- **Django authentication system** for login/logout and session management

### Frontend

- **HTML**
- **CSS**
- **Bootstrap 4**
- **django-crispy-forms** for form rendering
- **django-material** for UI/admin-related styling support

### Machine Learning and Data Handling

- **NumPy** for numerical operations
- **Pandas** for dataset loading and preprocessing
- **scikit-learn** for model-related tooling and compatibility
- **joblib** for saving and loading trained models

### Database

- **SQLite** for local project data storage

### Containerization

- **Docker**
- **Docker Compose**

## Software Engineering Principles Used

- **MVT architecture** through Django's Model-View-Template pattern
- **Modular design** by separating views, models, forms, templates, and ML logic
- **Reusability** through separate training and prediction components
- **Validation and error handling** for user input and model loading
- **Portability** through environment-based settings and Docker support

## Project Structure

- `academic_evaluation_project/` - Django project settings and configuration
- `student_evaluation/` - core app logic, forms, views, ML integration, and training code
- `templates/` - HTML templates
- `static/` - static assets such as CSS and images
- `trained_models/Student_Prediction_Model.pkl` - saved trained prediction model
- `requirements.txt` - Python dependencies
- `Dockerfile` and `docker-compose.yml` - container setup

## How To Run The Project Locally

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd academic-evaluation-system
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

On Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run migrations

```bash
python manage.py migrate
```

### 6. Start the development server

```bash
python manage.py runserver
```

### 7. Open the application

Visit:

```text
http://127.0.0.1:8000/
```

## How To Run With Docker

If Docker Desktop is installed and running:

```bash
docker compose up --build
```

Then open:

```text
http://127.0.0.1:8000/
```

If port `8000` is already in use, start the container on a different host port.

PowerShell example:

```powershell
$env:HOST_PORT="8001"
docker compose up --build
```

Then open:

```text
http://127.0.0.1:8001/
```

To stop the containers:

```bash
docker compose down
```

To stop and remove the saved SQLite volume:

```bash
docker compose down -v
```

## Model Training

The dataset file is not included in this repository. If you want to retrain the model, place the dataset at the project root as `dataset.csv`, or provide a custom path.

Example:

```bash
python -m student_evaluation.TrainTest --dataset path/to/dataset.csv
```

By default, the model will be saved to:

```text
trained_models/Student_Prediction_Model.pkl
```

## Academic Scope

As a BSc CSIT major project, this system represents the integration of:

- web development
- database management
- machine learning
- user authentication
- prediction system design
- academic problem-solving through software

It was built as a practical project to demonstrate how computer science concepts can be used to create an intelligent academic support system.

## Notes

- The current web application loads a trained model from the `trained_models/` directory.
- SQLite is used for simplicity in local development.
- The repository includes custom Decision Tree and Random Forest implementations for academic and experimental purposes.
- Docker files are included to simplify setup on another machine.

## Author

Developed as my **BSc CSIT Major Project**.
