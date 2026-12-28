from race import *
small=[
 ('sk','1','fft',3,3,48),
 ('sk','1','fft',3,3,46),
 ('g','.8','fft',3,3,46),
 ('g','.8','fft',3,3,36)]
with cf.ThreadPoolExecutor(6) as pool:
    for i,s in enumerate(small):run(s,i+14,pool,steps=16)
