# AWS EC2 Setup Guide — Customer Intelligence System

## Prerequisites
- AWS Account with EC2 access
- SSH key pair (.pem file)
- Basic Linux command line knowledge

---

## Step 1: Launch EC2 Instance

1. Go to **AWS Console → EC2 → Launch Instance**
2. **Name**: `customer-intelligence-server`
3. **AMI**: Ubuntu Server 22.04 LTS (Free Tier eligible)
4. **Instance Type**: `t2.micro` (Free Tier) or `t3.small` (recommended for better performance)
5. **Key Pair**: Select or create a new key pair → Download `.pem` file
6. **Security Group**: Create new with these rules:

| Type       | Port  | Source    | Description           |
|-----------|-------|-----------|----------------------|
| SSH        | 22    | My IP     | SSH access            |
| HTTP       | 80    | 0.0.0.0/0 | Web access (Nginx)    |
| Custom TCP | 8501  | 0.0.0.0/0 | Streamlit dashboard   |
| Custom TCP | 8000  | 0.0.0.0/0 | FastAPI endpoint      |

7. **Storage**: 20 GB gp3 (Free Tier allows up to 30 GB)
8. Click **Launch Instance**

---

## Step 2: Connect via SSH

```bash
# Set permissions on key file
chmod 400 your-key.pem

# Connect to EC2
ssh -i your-key.pem ubuntu@<EC2-PUBLIC-IP>
```

---

## Step 3: Install Dependencies

```bash
# Update packages
sudo apt-get update -y && sudo apt-get upgrade -y

# Install Python & tools
sudo apt-get install -y python3 python3-pip python3-venv git nginx

# Verify
python3 --version
pip3 --version
```

---

## Step 4: Upload Project

### Option A: Git Clone (if repo is on GitHub)
```bash
cd ~
git clone https://github.com/YOUR_USERNAME/customer-intelligence.git
cd customer-intelligence
```

### Option B: SCP Upload (from local machine)
```bash
# From your local machine:
scp -i your-key.pem -r ./project-folder ubuntu@<EC2-PUBLIC-IP>:/home/ubuntu/customer-intelligence
```

### Option C: Use the deploy script
```bash
# From your local machine:
export EC2_HOST=<EC2-PUBLIC-IP>
export EC2_KEY=~/.ssh/your-key.pem
bash aws/deploy.sh
```

---

## Step 5: Setup Python Environment

```bash
cd ~/customer-intelligence
python3 -m venv venv
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

---

## Step 6: Configure Environment Variables

```bash
cp .env.example .env
nano .env

# Fill in your AWS credentials:
# AWS_ACCESS_KEY_ID=your_key
# AWS_SECRET_ACCESS_KEY=your_secret
# AWS_REGION=ap-south-1
# S3_BUCKET_NAME=customer-intelligence-ml
```

---

## Step 7: Train the Model

```bash
source venv/bin/activate
python train_pipeline.py
```

This will generate all model artifacts in the `models/` directory.

---

## Step 8: Start Services

### Manual Start (for testing)
```bash
# Terminal 1: Streamlit
streamlit run streamlit_app/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true

# Terminal 2: FastAPI
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### Production Start (systemd)
See the `aws/deploy.sh` script for systemd service configuration.

---

## Step 9: Verify Deployment

| Service    | URL                              |
|-----------|----------------------------------|
| Dashboard  | `http://<EC2-IP>:8501`          |
| API Docs   | `http://<EC2-IP>:8000/docs`     |
| Health     | `http://<EC2-IP>:8000/health`   |

---

## Step 10: Upload to S3 (Optional)

```bash
source venv/bin/activate

# Upload model artifacts
python aws/s3_utils.py upload-models

# Upload dataset
python aws/s3_utils.py upload-data

# List S3 contents
python aws/s3_utils.py list
```

---

## Troubleshooting

### Services not starting
```bash
sudo systemctl status streamlit
sudo systemctl status fastapi
sudo journalctl -u streamlit -f
sudo journalctl -u fastapi -f
```

### Port already in use
```bash
sudo lsof -i :8501
sudo lsof -i :8000
sudo kill -9 <PID>
```

### Memory issues on t2.micro
```bash
# Add swap space
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```
