from pathlib import Path
import hashlib,json,sys
import numpy as np
def read(p):
    arr=Path(p+'.scores').read_text().splitlines()
    cross=Path(p+'.cross').read_text().splitlines()
    assert len(arr)==len(cross)
    for row,ref in zip(arr,cross):
        name,split,n,ok,digest=row.split()
        name2,count,miss=ref.split()
        raw=Path(name).read_bytes()
        assert name==name2 and miss=='0'
        assert len(raw)==int(n)<=10240 and hashlib.sha256(raw).hexdigest()==digest
        assert all(32<=b<127 for b in raw)
        policy=name.split('__')[1][:-3]
        times={'one':0,'5':4,'9':9,'all':13,'zoom':11,'rot':11}[policy.split('_')[-1]]
        yield name,int(n),int(ok),int(count),1+int(count)*times/10000
def table(ns):
    print('|程序|字节|正确率|错误|追加推理的图片数|平均前向次数|')
    print('|---|---:|---:|---:|---:|---:|')
    for p in ns:
        for name,size,ok,count,cost in read(p):
            print(f'|[{name}]({name})|{size}|{ok/100:.2f}%|{10000-ok}|{count}|{cost:.4f}|')
if __name__=='__main__':
    print('## 验证集结果\n')
    table(['m50000_0_1.npz','m50000_0_2.npz','m50000_1_2.npz'])
    print('\n## MNIST 官方测试集结果\n')
    table(['m60000_0_2.npz','m60000_1_2.npz'])
    y=np.load(sys.argv[1])['y_test']
    def error(name):
        return np.concatenate([np.load(name+'.'+str(i)+'.npy') for i in range(10)])!=y
    errs=[]
    for idx in (0,1):
        results=list(read(f'm60000_{idx}_2.npz'))
        old=error(results[0][0]);e=error(results[-1][0])
        errs.append(e)
        print(f'\n结构 {idx} 的动态推理纠正了 {(old&~e).sum()} 张，新增了 {(e&~old).sum()} 张错误。')
    print(f'\n两个最终方案共同出错 {np.logical_and(*errs).sum()} 张。')
