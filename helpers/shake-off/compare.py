import json,sys,statistics as st
A,B=({r['name']:r for r in map(json.loads,open(f))} for f in sys.argv[1:3])
k=[n for n in A if n in B]; print('both',len(k),'found main',sum(A[n]['found'] for n in k),'new',sum(B[n]['found'] for n in k))
print('lost',[(n,A[n]['s'],B[n]['s'],B[n]['why'],B[n]['out_of_time']) for n in k if A[n]['found'] and not B[n]['found']]); print('gained',[(n,A[n]['s'],B[n]['s'],A[n]['out_of_time']) for n in k if B[n]['found'] and not A[n]['found']])
print('median s main',st.median(A[n]['s'] for n in k),'new',st.median(B[n]['s'] for n in k),'sum',round(sum(A[n]['s'] for n in k)),round(sum(B[n]['s'] for n in k)))
g=[n for n in k if A[n]['command']=='grasp' and A[n]['found']]; print('grasps with same orders',sum(A[n]['digest']==B[n]['digest'] for n in g),'of',len(g))
b=[n for n in k if A[n]['found'] and B[n]['found']]; print('same orders of all found by both',sum(A[n]['digest']==B[n]['digest'] for n in b),'of',len(b), 'median s of these',st.median(A[n]['s'] for n in b),st.median(B[n]['s'] for n in b))
tip=lambda r:any(n[3].startswith('off after') for n in r['notes'] if n[3])
print('won after tipping',[n for n in k if B[n]['found'] and (B[n]['notes'][-1][3] or '').startswith('off')],'won by aiming again',[n for n in k if B[n]['found'] and B[n]['notes'][-1][4]],'any tip tried',sum(any(x[3] for x in B[n]['notes']) for n in k))
