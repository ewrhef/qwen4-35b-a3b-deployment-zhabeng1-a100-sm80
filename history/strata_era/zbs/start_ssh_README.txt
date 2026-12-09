A100 fixed-SSH task package

1. Upload start_ssh.zip as the task package.
2. Start command: sed -i 's/\r$//' start_ssh.sh && bash start_ssh.sh
3. Wait for "Registered tunnel connection" in the task log.
4. Connect: ssh <POD>
5. Do not kill start_ssh.sh, the sleep loop, or cloudflared.
