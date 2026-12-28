"""Extract the trained model's printable payload without executing it."""
import ast
import hashlib
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'experiments/byte10k/m60000_0_2__48_all.py'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='d52e2ecf491b757ff5104c5a676982591249e5f041981b76d3f73c0a29dae2f5'
key,=[n.value for n in ast.walk(ast.parse(p.read_bytes())) if isinstance(n,ast.Constant) and isinstance(n.value,bytes)]
assert len(key)==9140
for i in range(0,len(key),32):
    print(','.join(str(b-35) for b in key[i:i+32])+',')
