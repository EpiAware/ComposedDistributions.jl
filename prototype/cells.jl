# Prototype for scoring grouped records of dates by cells (issue #607).
# Not package code. Run with the environment in test/ad.
#
# `build(parent, records, counts)` reads the records once. `parent[e]` is the
# event that event `e` follows, 0 for the first. A record is the day of each
# event, `MISS` when missing, then the follow-up day or `MISS`.
# `score(laws, plan, Rule(n))` scores them with `n` points a day.
using ComposedDistributions, Distributions, CensoredDistributions, Random, ForwardDiff, LinearAlgebra
const C=ComposedDistributions; us(f,n)=(f();f();round(minimum(@elapsed(f()) for _ in 1:n)*1e3,sigdigits=3))
gl(n)=(e=eigen(SymTridiagonal(zeros(n),[i/sqrt(4i^2-1) for i in 1:n-1])); ((e.values.+1)./2, e.vectors[1,:].^2))
struct Rule{N,M}; x::NTuple{N,Float64}; w::NTuple{N,Float64}; r::NTuple{M,Float64}; rw::NTuple{M,Float64}; end
const gl2=Tuple.(gl(16))
const PH=Ref(false)
phi(t)=PH[] ? sin(pi*t/2)^2 : t; dphi(t)=PH[] ? pi/2*sin(pi*t) : 1.0; inv_(v)=PH[] ? 2/pi*asin(sqrt(clamp(v,0.0,1.0))) : v
Rule(n)=(a=gl(n);b=gl(24); Rule(Tuple(phi.(a[1])),Tuple(a[2].*dphi.(a[1])),Tuple(b[1].^4),Tuple(4 .*b[1].^3 .*b[2])))
lag(x,j,z)=(p=1.0; for k in eachindex(x); k==j||(p*=(z-x[k])/(x[j]-x[k])); end; p)
# topology: parent[e] (0 for the root); step e-1 leads to event e. day -1: missing
struct Terms; key::Vector{Int}; fac::Vector{Int}; gap::Vector{Int}; next::Vector{Int}; end # CSR: key->factors->terms; next 0 = nothing after, -1 = survival
struct Prog; parent::Vector{Int}; gaps::Vector{Vector{Int}}; ends::Vector{Vector{Int}}; waits::Vector{Vector{Int}}
 key::Vector{Vector{Int}}; step::Vector{Vector{Int}}; fac::Vector{Vector{Int}}; gap::Vector{Vector{Int}}; next::Vector{Vector{Int}}; counts::Vector{Int}; end
const MISS=typemin(Int)
function build(parent,recs,counts) # recs: tuples of days (MISS = missing), last entry follow-up (MISS none)
 n=length(parent); kids=[findall(==(e),parent) for e in 1:n]; sub=[Int[] for _ in 1:n]; for e in n:-1:1; sub[e]=vcat(e,(sub[k] for k in kids[e])...); end
 memo=[Dict{Vector{Int},Int}() for _ in 1:n]; idx(d)=(k->get!(()->length(d)+1,d,k))
 G=[Dict{Int,Int}() for _ in 1:n]; En=[Dict{Int,Int}() for _ in 1:n]; Wt=[Dict{Int,Int}() for _ in 1:n]
 key=[Int[1] for _ in 1:n]; step=[Int[] for _ in 1:n]; fac=[Int[1] for _ in 1:n]; gap=[Int[] for _ in 1:n]; nxt=[Int[] for _ in 1:n]
 rel(e,day,r)=(v=Int[]; for s in sub[e]; s==e&&continue; push!(v,r[s]==MISS ? MISS : r[s]-day); end; push!(v,r[end]==MISS ? MISS : r[end]-day); v)
 function visit(e,day,r)
  k=rel(e,day,r); haskey(memo[e],k)&&return memo[e][k]
  F=Tuple{Int,Vector{Tuple{Int,Int}}}[]
  for c in kids[e]
   seen=[r[s] for s in sub[c] if r[s]!=MISS]; T=Tuple{Int,Int}[]
   if r[c]!=MISS || !isempty(seen)
    for d in (r[c]!=MISS ? (r[c]:r[c]) : (day:minimum(seen)))
     q=visit(c,d,r); push!(T, q==0 ? (idx(En[c])(d-day),0) : (idx(G[c])(d-day),q)); end
   elseif r[end]!=MISS; push!(T,(idx(Wt[c])(r[end]-day),-1)); end
   isempty(T)||push!(F,(c,T)); end
  isempty(F)&&return (memo[e][k]=0)
  for (c,T) in F; push!(step[e],c); for (g,q) in T; push!(gap[e],g); push!(nxt[e],q); end; push!(fac[e],length(gap[e])+1); end
  push!(key[e],length(step[e])+1); memo[e][k]=length(key[e])-1; end
 cn=Int[]; for (r,m) in zip(recs,counts); k=visit(1,r[1],r); k==0&&continue; k>length(cn)&&append!(cn,zeros(Int,k-length(cn))); cn[k]+=m; end
 list(d)=(v=zeros(Int,length(d)); for (g,i) in d; v[i]=g; end; v)
 Prog(parent,list.(G),list.(En),list.(Wt),key,step,fac,gap,nxt,cn); end
pl(x::Real)=x; pl(x::ForwardDiff.Dual)=pl(ForwardDiff.value(x))
# each operator is held as exp(scale) .* values, the scale a plain number
function scaled!(X,s,ls); p=-Inf; for l in ls; p=max(p,pl(l)); end; p; end
function ops(d,g::Vector{Int},en,wt,R::Rule{n},::Type{T}) where {n,T}
 A=zeros(T,n,n,length(g)); B=zeros(T,n,length(en)); W=zeros(T,n,length(wt)); a=zeros(length(g)); b=zeros(length(en)); w=zeros(length(wt))
 L=zeros(T,n,n); Q=zeros(T,n,length(R.r)); v1=zeros(T,n)
 for s in eachindex(g); h=g[s]
  if h>=2; for j in 1:n, i in 1:n; L[i,j]=C.logpdf_ad_safe(d,h+R.x[j]-R.x[i]); end
   a[s]=maximum(pl,L); for j in 1:n, i in 1:n; A[i,j,s]=R.w[j]*exp(L[i,j]-a[s]); end
  else st=C._is_steep(d); lo0=C._shortest(d)
   # the time since the step could start, from `from` to `to`, halved so that both ends are resolved
   pts(u)=(from=pl(h-u); to=from+1; from=max(from,0.0); mid=(from+to)/2; (x1,w1)=C._near_nodes(from,mid,st); (r2,q2)=gl2; x2=to .-(to-mid).*r2.^2; w2=(to-mid).*2 .*r2.*q2; ((x1...,x2...),(w1...,w2...)))
   top=-Inf; for i in 1:n; xs,_=pts(R.x[i]); for x in xs; top=max(top,pl(C.logpdf_ad_safe(d,x))); end; end; a[s]=top
   for i in 1:n; u=R.x[i]; xs,ws=pts(u); for q in eachindex(xs); f=ws[q]*exp(C.logpdf_ad_safe(d,xs[q])-top); t=inv_(xs[q]+u-h); for j in 1:n; A[i,j,s]+=f*lag(map(inv_,R.x),j,t); end; end; end; end; end
 for s in eachindex(en); e=en[s]
  for i in 1:n; u=R.x[i]; v1[i]= e>=1 ? lwin(d,e-u,e+1-u) : lcdf(d,e+1-u); end
  b[s]=maximum(pl,v1); for i in 1:n; B[i,s]=exp(v1[i]-b[s]); end; end
 for s in eachindex(wt); for i in 1:n; v1[i]=C.logccdf_ad_safe(d,wt[s]-R.x[i]); end; w[s]=maximum(pl,v1); for i in 1:n; W[i,s]=exp(v1[i]-w[s]); end; end
 (A,B,W,a,b,w); end
lwin(d,x,y)= pl(C.cdf_ad_safe(d,x))>.5 ? (l=C.logccdf_ad_safe(d,x); l+log(-expm1(C.logccdf_ad_safe(d,y)-l))) : (l=lcdf(d,y); l+log(-expm1(lcdf(d,x)-l)))
allops(::Tuple{},P,e,R,T)=()
allops(ds::Tuple,P,e,R,T)=(ops(first(ds),P.gaps[e],P.ends[e],P.waits[e],R,T),allops(Base.tail(ds),P,e+1,R,T)...)
function pass(O,P,R::Rule{n},::Type{T}) where {n,T}
 N=length(P.parent); M=Vector{Matrix{T}}(undef,N); Z=Vector{Vector{Float64}}(undef,N)
 for e in N:-1:1; K=length(P.key[e])-1; m=ones(T,n,K); z=zeros(K); tmp=zeros(T,n)
  for k in 1:K; for f in P.key[e][k]:P.key[e][k+1]-1
   c=P.step[e][f]; A,B,W,sa,sb,sw=O[c-1]; fill!(tmp,zero(T)); rg=P.fac[e][f]:P.fac[e][f+1]-1; top=-Inf
   for t in rg; s=P.gap[e][t]; q=P.next[e][t]; top=max(top,q==0 ? sb[s] : q<0 ? sw[s] : sa[s]+Z[c][q]); end
   for t in rg; s=P.gap[e][t]; q=P.next[e][t]
    if q==0; y=exp(sb[s]-top); for i in 1:n; tmp[i]+=y*B[i,s]; end
    elseif q<0; y=exp(sw[s]-top); for i in 1:n; tmp[i]+=y*W[i,s]; end
    else mc=M[c]; y=exp(sa[s]+Z[c][q]-top); y==0&&continue; for j in 1:n; mj=y*mc[j,q]; for i in 1:n; tmp[i]+=A[i,j,s]*mj; end; end; end; end
   z[k]+=top; for i in 1:n; m[i,k]*=tmp[i]; end; end
   p=0.0; for i in 1:n; p=max(p,abs(pl(m[i,k]))); end; if p>0; z[k]+=log(p); for i in 1:n; m[i,k]/=p; end; end; end
  M[e]=m; Z[e]=z; end
 t=zero(T); m=M[1]; for k in axes(m,2); s=zero(T); for a in 1:n; s+=R.w[a]*m[a,k]; end; t+=P.counts[k]*(log(s)+Z[1][k]); end; t; end
score(ds::Tuple,P,R,::Type{T}) where T=pass(collect(allops(ds,P,2,R,T)),P,R,T)
score(ds::Tuple,P,R)=score(ds,P,R,promote_type(map(partype,ds)...))
one_(ds,P,R)=C.EpiAwareADTools.forward_differentiated(score,ds,P,R)
lcdf(d,x)=log(C.cdf_ad_safe(d,x))
using EpiAwareADTools: forward_differentiated, Constant
struct Laws{T<:Tuple} <: ContinuousUnivariateDistribution; ds::T; end
score(l::Laws,P,R)=score(l.ds,P,R)
oneL(ds,P,R)=forward_differentiated(score,Laws(ds),Constant(P),Constant(R))

# Ten records scored by a direct integral, written independently.
if abspath(PROGRAM_FILE) == @__FILE__
    m = MISS
    laws = (
        LogNormal(1.3, 0.5), LogNormal(1.5, 0.5), LogNormal(0.2, 0.6),
        LogNormal(2.0, 0.45),
    )
    records = [
        (10, 13, 15, 16, 22) => -6.069000878344,
        (10, m, 15, 16, 22) => -20.76435925,
        (10, 13, m, 16, 22) => -5.419689492909,
        (10, 13, m, 20, m) => -14.183886449,
        (10, m, m, m, 22) => -39.151448718,
        (10, 13, 15, m, 22) => -26.07543051,
        (55, 57, 58, m, m) => -4.331723083300,
        (54, 57, m, m, m) => -2.510442290521,
        (58, m, m, m, m) => -0.063614694566,
        (10, 10, 10, 10, 10) => -41.760658982266,
    ]
    for (r, v) in records
        plan = build([0, 1, 1, 3, 3], [(r..., 60)], [1])
        println(r, " ", score(laws, plan, Rule(16)) - v)
    end
end
