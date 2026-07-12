#  Deployment Guide

## Deployment Options

| Option | Difficulty | Best For |
|--------|-----------|----------|
| **Local** | Easy | Development & testing |
| **Docker** | Medium | Consistent environments |
| **AWS EC2** | Advanced | Production deployment |

---

## Option 1: Local Development

### Prerequisites
- Python 3.11+
- pip

### Steps

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Train models
python train_pipeline.py

# Start Streamlit dashboard
streamlit run streamlit_app/app.py

# Start FastAPI (separate terminal)
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Access
- Dashboard: http://localhost:8501
- API Docs: http://localhost:8000/docs

---

## Option 2: Docker Deployment

### Prerequisites
- Docker & Docker Compose

### Steps

```bash
# Build and start services
docker-compose up --build -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f streamlit
docker-compose logs -f api

# Stop services
docker-compose down
```

### Access
- Dashboard: http://localhost:8501
- API: http://localhost:8000/docs

---

## Option 3: AWS EC2 Deployment

### Prerequisites
- AWS account
- EC2 instance (Ubuntu 22.04)
- SSH key pair

### Quick Deploy

```bash
# Set environment variables
export EC2_HOST=<your-ec2-public-ip>
export EC2_KEY=~/.ssh/your-key.pem

# Run deployment script
bash aws/deploy.sh
```

### Manual Deploy

See [aws/ec2_setup.md](aws/ec2_setup.md) for detailed step-by-step instructions.

### Access
- Dashboard: http://<EC2-IP>:8501
- API: http://<EC2-IP>:8000/docs
- Via Nginx: http://<EC2-IP> (port 80)

---

## AWS S3 Integration

### Configure Credentials

```bash
cp .env.example .env

# Edit .env with your AWS credentials:
# AWS_ACCESS_KEY_ID=your_key
# AWS_SECRET_ACCESS_KEY=your_secret
# AWS_REGION=ap-south-1
# S3_BUCKET_NAME=customer-intelligence-ml
```

### Upload Artifacts to S3

```bash
# Upload trained model artifacts
python aws/s3_utils.py upload-models

# Upload dataset
python aws/s3_utils.py upload-data

# List S3 contents
python aws/s3_utils.py list
```

### Download Artifacts from S3

```bash
python aws/s3_utils.py download-models
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `AWS_ACCESS_KEY_ID` | - | AWS access key |
| `AWS_SECRET_ACCESS_KEY` | - | AWS secret key |
| `AWS_REGION` | `ap-south-1` | AWS region |
| `S3_BUCKET_NAME` | `customer-intelligence-ml` | S3 bucket name |
| `APP_ENV` | `production` | Application environment |
| `LOG_LEVEL` | `INFO` | Logging level |
| `API_HOST` | `0.0.0.0` | API bind host |
| `API_PORT` | `8000` | API bind port |

---

## Security Checklist

- [ ] Never commit `.env` file to Git
- [ ] Use IAM roles on EC2 instead of access keys when possible
- [ ] Enable HTTPS with SSL certificates (Let's Encrypt)
- [ ] Configure Security Groups to restrict access
- [ ] Add API authentication for production
- [ ] Enable CloudWatch monitoring and alerts
- [ ] Set up auto-scaling if needed

---

## Monitoring

### Logs
```bash
# Application logs
tail -f logs/app.log

# Systemd service logs
sudo journalctl -u streamlit -f
sudo journalctl -u fastapi -f
```

### Health Check
```bash
curl http://localhost:8000/health
```

### Docker Logs
```bash
docker-compose logs -f
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Model not found | Run `python train_pipeline.py` first |
| Port in use | `sudo lsof -i :8501` → `sudo kill -9 <PID>` |
| Memory error on t2.micro | Add swap: `sudo fallocate -l 2G /swapfile` |
| S3 access denied | Check IAM permissions and credentials |
| Streamlit not loading | Check `logs/app.log` for errors |
