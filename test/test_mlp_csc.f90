program test_mlp_csc
  use sklearn_neural_network,only:mlp_classifier,mlp_regressor
  use sklearn_csc,only:csc_matrix,csc_from_dense
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_value,ieee_quiet_nan
  implicit none
  type(mlp_regressor)::a,b
  type(mlp_classifier)::c,d
  type(csc_matrix)::x,before
  real(dp)::dense(8,4),y(8,2)
  real(dp),allocatable::p(:,:),q(:,:),values(:)
  integer::i,j,solver
  character(30)::mode
  call get_command_argument(1,mode)
  if(mode=='memory')then
    call memory_case();stop
  end if
  do j=1,4
    do i=1,8
      dense(i,j)=real(mod(i*j,7),dp)/5-.4_dp
    end do
  end do
  y(:,1)=dense(:,1)+.2_dp*dense(:,2);y(:,2)=sin(dense(:,3));x=csc_from_dense(dense);before=x
  if(mode=='nan')then
    x%data(1)=ieee_value(0._dp,ieee_quiet_nan);call a%fit(x,y);error stop 'NaN accepted'
  else if(mode=='tail_nan')then
    x%data=[x%data,ieee_value(0._dp,ieee_quiet_nan)];x%indices=[x%indices,1]
    call a%fit(x,y);error stop 'inactive NaN accepted'
  end if
  do solver=1,3
    a=mlp_regressor();a%hidden_layer_sizes=[4,3];a%activation='tanh';a%max_iter=3;a%batch_size=3;a%random_state=7
    if(solver==2)a%solver='sgd'
    if(solver==3)then
      a%solver='lbfgs';a%max_iter=1
    end if
    b=a;call a%fit(dense,y);call b%fit(x,y)
    p=a%predict_multioutput(dense);q=b%predict_multioutput(x)
    call require(maxval(abs(p-q))<1.e-10_dp,'CSC MLP multioutput solvers')
    call require(abs(a%score(dense,y)-b%score(x,y))<1.e-10_dp,'CSC joint response scoring')
  end do
  a=mlp_regressor();a%hidden_layer_sizes=[integer::];call a%partial_fit(x,y(:,1));call a%partial_fit(x,y(:,1))
  values=a%predict(x);call require(ieee_is_finite(a%score(x,y(:,1))),'CSC regressor vector methods')
  c%hidden_layer_sizes=[3];c%max_iter=2;call c%fit(x,[0,1,0,1,0,1,0,1])
  p=c%predict_proba(x);q=c%predict_log_proba(x)
  call require(size(c%predict(x))==8.and.all(ieee_is_finite(q)),'CSC classifier responses')
  call require(ieee_is_finite(c%score(x,[0,1,0,1,0,1,0,1])),'CSC classifier vector score')
  call c%partial_fit(x,reshape([0,1,0,1,0,1,0,1],[8,1]),classes=[0,1])
  call d%partial_fit(x,reshape([0,1,0,1,0,1,0,1,1,0,1,0,1,0,1,0],[8,2]),classes=[0,1])
  call d%partial_fit(x,reshape([0,1,0,1,0,1,0,1,1,0,1,0,1,0,1,0],[8,2]))
  call require(size(d%predict_indicator(x),2)==2,'CSC multilabel methods')
  call require(all(x%indptr==before%indptr).and.all(x%indices==before%indices).and.all(x%data==before%data),'CSC caller preserved')
  print *,'MLP CSC solvers, targets, streaming and queries: PASS'
contains
  subroutine memory_case()
    integer,parameter::n=4000,p=100000
    type(csc_matrix)::x
    type(mlp_regressor)::model
    real(dp),allocatable::values(:)
    integer::i
    x%n_rows=n;x%n_cols=p;allocate(x%indptr(p+1),x%indices(n),x%data(n))
    x%indptr=1;x%indptr(p+1)=n+1;x%indices=[(i,i=1,n)];x%data=.1_dp
    model%hidden_layer_sizes=[integer::];model%solver='sgd';model%max_iter=1
    call model%fit(x,spread(.2_dp,1,n));call model%partial_fit(x,spread(.2_dp,1,n));values=model%predict(x)
    call require(all(ieee_is_finite(values)).and.model%n_features_in_==p,'large CSC MLP predictions')
    print *,'Large CSC MLP memory case: PASS'
  end subroutine
end program
