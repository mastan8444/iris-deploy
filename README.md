#  Iris ML API Deployment (FastAPI + Docker + Azure)

## Overview
This project demonstrates end-to-end deployment of a Machine Learning model using FastAPI, Docker, and Microsoft Azure. The API predicts Iris flower species based on input features.

---

## Tech Stack
- Python
- Scikit-learn
- FastAPI
- Docker
- Azure Container Registry (ACR)
- Azure Container Apps

---

##  Project Structure

iris-deploy/
│
├── app/
│ ├── main.py
│ ├── iris_model.pkl
│
├── train_model.py
├── requirements.txt
├── Dockerfile
└── README.md


---

##  Workflow

Train Model → FastAPI API → Docker Image → Push to ACR → Deploy on Azure → Live API


---

##  API Endpoints

### Health Check

GET /health


### Prediction

POST /predict


**Sample Input**
```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
## Run Locally
docker build -t iris-api:v1 .
docker run -p 8080:8080 iris-api:v1

Open: http://localhost:8080/docs

Deployment (Azure)
az login
az acr create --resource-group iris-lab-rg --name <registry-name> --sku Basic
az acr login --name <registry-name>

docker tag iris-api:v1 <registry-name>.azurecr.io/iris-api:v1
docker push <registry-name>.azurecr.io/iris-api:v1

az containerapp create \
  --name iris-api \
  --resource-group iris-lab-rg \
  --environment iris-env \
  --image <registry-name>.azurecr.io/iris-api:v1 \
  --target-port 8080 \
  --ingress external
Features
ML model deployment
REST API using FastAPI
Docker containerization
Cloud deployment on Azure
