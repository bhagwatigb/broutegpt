import sys
import subprocess

# Run verify_routing_cooldowns.py and check exit code
result = subprocess.run(['python3', 'verify_routing_cooldowns.py'], capture_output=True, text=True)
if result.returncode != 0:
    print('verify_routing_cooldowns.py failed:', result.stderr)
    sys.exit(1)

# Check broutegpt.py imports by importing it or checking module attributes
try:
    import broutegpt
    assert hasattr(broutegpt, 'FreeLLMRouter')
    assert hasattr(broutegpt, 'load_all_api_keys')
except Exception as e:
    print('broutegpt.py re-export check failed:', e)
    sys.exit(1)

print('All checks passed')
