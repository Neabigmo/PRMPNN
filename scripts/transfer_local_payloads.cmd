@echo off
setlocal
set "KEY=H:\prif_rna_rootcause_gfs2tsxz\cloud_transfer_ed25519"
set "DEST=H:\2026try\Claude_pr\PRMPNN\data\complexes"
set "SSH_LOG=H:\2026try\Claude_pr\PRMPNN\artifacts\local_payload_transfer_ssh.log"
set "TAR_LOG=H:\2026try\Claude_pr\PRMPNN\artifacts\local_payload_transfer_tar.log"

ssh -o ServerAliveInterval=30 -i "%KEY%" -p 45169 root@connect.cqa1.seetacloud.com "unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy; cd /root/autodl-tmp/pri/experiments/PRMPNN/data/complexes && tar -chf - train val" 2>>"%SSH_LOG%" | tar -xf - -C "%DEST%" 2>>"%TAR_LOG%"
exit /b %ERRORLEVEL%
