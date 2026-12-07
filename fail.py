(generic) ubuntu@192.168.95.96 /home/ubuntu/da-hf1-rubin (master) $ pixi install
 WARN Using local manifest /home/ubuntu/da-hf1-rubin/pixi.toml rather than /opt/_global/code-server/pixi.toml from environment variable `PIXI_WORKSPACE_MANIFEST`
  ⠈ default:linux-64     [00:00:05] resolving pyyaml==6.0.3                                                                     Error:   × failed to solve the pypi requirements of environment 'default' for platform 'linux-64'
  ├─▶ failed to resolve pypi dependencies
  ├─▶ Request failed after 3 retries in 5.5s
  ├─▶ Failed to fetch: https://pypi.org/simple/catboost/
  ├─▶ error sending request for url (https://pypi.org/simple/catboost/)
  ├─▶ client error (Connect)
  ├─▶ dns error
  ├─▶ error resolving DNS
  ╰─▶ failed to lookup address information: Name does not resolve
