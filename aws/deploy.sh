#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════
# AWS EC2 Deployment Script — Customer Intelligence System
# ═══════════════════════════════════════════════════════════════════════════
# Usage: bash aws/deploy.sh
# Prerequisites: SSH access to EC2 instance, AWS CLI configured
# ═══════════════════════════════════════════════════════════════════════════

set -e

echo "═══════════════════════════════════════════════════════════════"
echo "  🚀 Customer Intelligence System — EC2 Deployment"
echo "═══════════════════════════════════════════════════════════════"

# ── Configuration ─────────────────────────────────────────────────────────
EC2_USER="ubuntu"
EC2_HOST="${EC2_HOST:-your-ec2-public-ip}"
EC2_KEY="${EC2_KEY:-~/.ssh/your-key.pem}"
PROJECT_DIR="/home/ubuntu/customer-intelligence"
STREAMLIT_PORT=8501
API_PORT=8000

echo "EC2 Host: $EC2_HOST"
echo "Project Dir: $PROJECT_DIR"

# ── Step 1: Update & Install Dependencies ─────────────────────────────────
echo ""
echo "📦 Step 1: Installing system dependencies..."
ssh -i "$EC2_KEY" "$EC2_USER@$EC2_HOST" << 'REMOTE_SCRIPT'
    sudo apt-get update -y
    sudo apt-get install -y python3 python3-pip python3-venv git nginx

    echo "✅ System dependencies installed."
REMOTE_SCRIPT

# ── Step 2: Upload Project Files ──────────────────────────────────────────
echo ""
echo "📤 Step 2: Uploading project files..."
rsync -avz --progress \
    --exclude '.git' \
    --exclude '__pycache__' \
    --exclude '*.pyc' \
    --exclude '.env' \
    --exclude 'logs/' \
    -e "ssh -i $EC2_KEY" \
    ./ "$EC2_USER@$EC2_HOST:$PROJECT_DIR/"

echo "✅ Project files uploaded."

# ── Step 3: Setup Python Environment ─────────────────────────────────────
echo ""
echo "🐍 Step 3: Setting up Python virtual environment..."
ssh -i "$EC2_KEY" "$EC2_USER@$EC2_HOST" << REMOTE_SCRIPT
    cd $PROJECT_DIR

    python3 -m venv venv
    source venv/bin/activate

    pip install --upgrade pip
    pip install -r requirements.txt

    echo "✅ Python environment ready."
REMOTE_SCRIPT

# ── Step 4: Run Training Pipeline ─────────────────────────────────────────
echo ""
echo "🤖 Step 4: Running training pipeline..."
ssh -i "$EC2_KEY" "$EC2_USER@$EC2_HOST" << REMOTE_SCRIPT
    cd $PROJECT_DIR
    source venv/bin/activate

    python train_pipeline.py

    echo "✅ Model training complete."
REMOTE_SCRIPT

# ── Step 5: Create Systemd Services ──────────────────────────────────────
echo ""
echo "⚙️  Step 5: Creating systemd services..."
ssh -i "$EC2_KEY" "$EC2_USER@$EC2_HOST" << REMOTE_SCRIPT
    # Streamlit Service
    sudo tee /etc/systemd/system/streamlit.service > /dev/null << EOF
[Unit]
Description=Customer Intelligence Streamlit Dashboard
After=network.target

[Service]
User=ubuntu
WorkingDirectory=$PROJECT_DIR
ExecStart=$PROJECT_DIR/venv/bin/streamlit run streamlit_app/app.py --server.port=$STREAMLIT_PORT --server.address=0.0.0.0 --server.headless=true
Restart=always
RestartSec=3
Environment=PATH=$PROJECT_DIR/venv/bin:/usr/bin

[Install]
WantedBy=multi-user.target
EOF

    # FastAPI Service
    sudo tee /etc/systemd/system/fastapi.service > /dev/null << EOF
[Unit]
Description=Customer Intelligence FastAPI
After=network.target

[Service]
User=ubuntu
WorkingDirectory=$PROJECT_DIR
ExecStart=$PROJECT_DIR/venv/bin/uvicorn api.main:app --host 0.0.0.0 --port=$API_PORT
Restart=always
RestartSec=3
Environment=PATH=$PROJECT_DIR/venv/bin:/usr/bin

[Install]
WantedBy=multi-user.target
EOF

    sudo systemctl daemon-reload
    sudo systemctl enable streamlit fastapi
    sudo systemctl start streamlit fastapi

    echo "✅ Services created and started."
REMOTE_SCRIPT

# ── Step 6: Configure Nginx (Optional) ───────────────────────────────────
echo ""
echo "🌐 Step 6: Configuring Nginx reverse proxy..."
ssh -i "$EC2_KEY" "$EC2_USER@$EC2_HOST" << REMOTE_SCRIPT
    sudo tee /etc/nginx/sites-available/customer-intelligence > /dev/null << EOF
server {
    listen 80;
    server_name _;

    location / {
        proxy_pass http://127.0.0.1:$STREAMLIT_PORT;
        proxy_http_version 1.1;
        proxy_set_header Upgrade \\\$http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host \\\$host;
        proxy_set_header X-Real-IP \\\$remote_addr;
        proxy_read_timeout 86400;
    }

    location /api/ {
        proxy_pass http://127.0.0.1:$API_PORT/;
        proxy_set_header Host \\\$host;
        proxy_set_header X-Real-IP \\\$remote_addr;
    }
}
EOF

    sudo ln -sf /etc/nginx/sites-available/customer-intelligence /etc/nginx/sites-enabled/
    sudo rm -f /etc/nginx/sites-enabled/default
    sudo nginx -t && sudo systemctl restart nginx

    echo "✅ Nginx configured."
REMOTE_SCRIPT

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  ✅ DEPLOYMENT COMPLETE!"
echo "═══════════════════════════════════════════════════════════════"
echo ""
echo "  🌐 Dashboard:  http://$EC2_HOST"
echo "  📡 API:        http://$EC2_HOST/api/docs"
echo "  📊 Streamlit:  http://$EC2_HOST:$STREAMLIT_PORT"
echo "  🔧 API Direct: http://$EC2_HOST:$API_PORT/docs"
echo ""
echo "  Useful commands:"
echo "    sudo systemctl status streamlit"
echo "    sudo systemctl status fastapi"
echo "    sudo journalctl -u streamlit -f"
echo "    sudo journalctl -u fastapi -f"
echo ""
