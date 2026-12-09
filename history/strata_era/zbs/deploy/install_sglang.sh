#!/bin/bash
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export PIP_DEFAULT_TIMEOUT=120
/usr/bin/python3 -m venv /opt/venv-sglang
/opt/venv-sglang/bin/pip install -q -U pip setuptools wheel >> /root/deploy_logs/pip3.log 2>&1
/opt/venv-sglang/bin/pip install sglang==0.5.22 >> /root/deploy_logs/pip3.log 2>&1
rc=$?
echo "SGLANG_INSTALL_DONE rc=$rc at $(date -u)" >> /root/deploy_logs/pip3.log
if [ $rc -eq 0 ]; then
  cd /opt
  /opt/venv-sglang/bin/python -c "import torch;print('torch',torch.__version__,torch.version.cuda,torch.cuda.is_available())" >> /root/deploy_logs/pip3.log 2>&1
  /opt/venv-sglang/bin/python -c "import sglang;print('sglang',sglang.__version__)" >> /root/deploy_logs/pip3.log 2>&1
fi
