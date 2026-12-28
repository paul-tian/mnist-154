"""Build and test the native classifier from the repository root on macOS."""
import hashlib,json,sys,subprocess,tempfile
from pathlib import Path
import numpy as np

def run(exe,x):
    p=subprocess.run([exe],input=x.tobytes(),capture_output=True,check=True)
    data=np.array([list(map(int,r.split(b','))) for r in p.stdout.splitlines()])
    peak,workspace=map(int,p.stderr.split())
    return data,peak,workspace

def main():
    if sys.platform!='darwin':
        sys.exit('The memory report assumes macOS ru_maxrss units')
    with open(sys.argv[1],'rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'
    a=np.load(sys.argv[1])
    x,y=a['x_test'],a['y_test']
    ref=np.loadtxt('experiments/byte10k/timings.csv',skiprows=1,delimiter=',',dtype=int)
    with tempfile.TemporaryDirectory() as build:
        dest=Path(build)
        exe=dest/'mnist'
        (dest/'weights.inc').write_bytes(subprocess.check_output([sys.executable,'native/weights.py']))
        cc='/usr/bin/clang'
        subprocess.run([cc,'-O3','-std=c11','-Wall','-Wextra','-Werror','-I',dest,'native/mnist.c','-o',exe],check=True)
        data,peak,workspace=run(exe,np.concatenate([x[:100],x]))
        p,gate,ns=data[100:].T
        assert np.array_equal(p,ref[:,1]) and np.array_equal(gate,ref[:,2])
        rss=[run(exe,x[[0,151]*15])[1] for _ in range(3)]
        result=dict(compiler=subprocess.check_output([cc,'--version'],text=True).splitlines()[0],
                    executable_bytes=exe.stat().st_size,static_work_bytes=workspace,
                    full_peak_bytes=peak,rss_bytes=rss,correct=int((p==y).sum()),
                    extra=int(gate.sum()),seconds_in_predict=ns.sum()/1e9,
                    mean_ms=ns.mean()/1e6,median_ms=np.median(ns)/1e6,
                    p95_ms=np.percentile(ns,95)/1e6,regular_ms=ns[gate==0].mean()/1e6,
                    extra_ms=ns[gate==1].mean()/1e6)
        print(json.dumps(result,indent=2))
if __name__=='__main__':
    main()
