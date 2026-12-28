"""Evaluate frozen keys. Never choose a model by these results."""
import json
from pathlib import Path
import numpy as np
from prepare import dataset, features

def export(key):
    assert len(key)==57 and all(32<=c<=126 and c not in (34,92) for c in key)
    src = (b'from numpy import*;d=gradient;p=argmin([*b"'+key+
           b'"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])')
    assert len(src)==154 and all(32<=c<=126 for c in src)
    return src

def predict(f, key):
    seeds = np.frombuffer(key, dtype=np.uint8).astype(np.int64)
    weights = seeds[None,:] ** np.arange(11,21)[:,None]
    return np.argmin(f @ weights.T,axis=1)

if __name__ == "__main__":
    key=Path('key.bin').read_bytes()
    src=export(key)
    Path('model154.py').write_bytes(src)
    data=dataset()
    train=np.load('train.npz')
    test=features(data['x_test'])
    report=[]
    for file in [*sorted(Path('.').glob('trial?.bin')),Path('key.bin')]:
        b=file.read_bytes()
        result={'key_file':file.name,'selected':b==key,
                'train_correct':int(sum(predict(train['x'],b)==train['y'])),
                'test_correct':int(sum(predict(test,b)==data['y_test']))}
        report.append(result)
        print(result)
    # Execute only the locally generated literal whose byte alphabet was validated above.
    code=compile(src,'model154.py','exec')
    env={}
    predictions=[]
    for image in data['x_test']:
        env['X']=image
        exec(code,env)
        predictions.append(int(env['p']))
    assert np.array_equal(predictions,predict(test,key))
    np.save('predictions.npy',np.array(predictions,dtype=np.uint8))
    print('All 10,000 byte-program predictions agree with batched inference.')
    Path('results.json').write_text(json.dumps(report,indent=2))
