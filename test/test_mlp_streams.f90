program test_mlp_streams
  use sklearn_common,only:dp,require
  use sklearn_neural_network,only:mlp_regressor,mlp_classifier
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_dense
  use sklearn_legacy_rng,only:legacy_random_state
  implicit none
  type(mlp_regressor)::a,b
  type(mlp_classifier)::c,d
  type(legacy_random_state)::r,s
  type(csr_matrix)::rows
  type(csc_matrix)::cols
  real(dp)::x(12,3),y(12,2),warm,left,right
  integer::labels(12),i,j
  do j=1,3
    do i=1,12
      x(i,j)=sin(real(i*j,dp))
    end do
  end do
  y(:,1)=sin(x(:,1));y(:,2)=cos(x(:,2));labels=merge(1,0,x(:,1)>0)
  rows=csr_from_dense(x);cols=csc_from_dense(x)
  a%hidden_layer_sizes=[4];a%max_iter=2;a%random_state=-1;b=a
  call r%seed(42);warm=r%normal();s=r
  call a%fit(cols,y,random_state=r);call b%fit(x,y,random_state=s)
  call require(maxval(abs(a%layers_(1)%weights-b%layers_(1)%weights))<1.e-12_dp,'MLP stream CSC/dense fitting')
  call a%partial_fit(rows,y,random_state=r);call b%partial_fit(x,y,random_state=s)
  left=r%normal();right=s%normal();call require(left==right,'MLP partial-fit stream continuity')
  c%hidden_layer_sizes=[3];c%random_state=-1;d=c
  call r%seed(123);s=r
  call c%partial_fit(cols,reshape(labels,[12,1]),[0,1],random_state=r)
  call d%partial_fit(x,labels,[0,1],random_state=s)
  call require(maxval(abs(c%layers_(1)%weights-d%layers_(1)%weights))<1.e-12_dp,'MLP column target stream forwarding')
  left=r%normal();right=s%normal();call require(left==right,'MLP column target stream tail')
  a%solver='lbfgs';a%max_iter=1;call a%fit(x,y,random_state=r)
  a%warm_start=.true.;s=r;call a%fit(x,y,random_state=r)
  left=r%normal();right=s%normal();call require(left==right,'MLP warm LBFGS consumes no random draws')
  print *,'MLP dense/CSR/CSC borrowed streams: PASS'
end program
