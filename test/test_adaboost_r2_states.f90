program test_adaboost_r2_states
 use sklearn_common,only:dp,require
 use sklearn_adaboost_regression,only:adaboost_regressor
 use sklearn_tree,only:decision_tree_regressor
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_csc,only:csc_from_csr
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_is_finite,ieee_is_negative,ieee_value,ieee_quiet_nan
 use,intrinsic::ieee_exceptions,only:ieee_get_flag,ieee_set_flag,ieee_invalid,ieee_divide_by_zero,ieee_overflow
 implicit none
 type(adaboost_regressor)::model
 type(csr_matrix)::train,query
 real(dp)::x(24,3),y(24),w(24),q(7,3),rate,maximum=0
 real(dp),allocatable::values(:,:),prediction(:),weights(:),manual(:,:)
 integer::u,ncases,c,seed,loss,scenario,weighted,storage,count,i,j,k,nmanual,groups=0,nans=0,infs=0,zeros=0,n
 character(512)::arg
 call get_command_argument(1,arg)
 if(len_trim(arg)==0)then
  call smoke();print *,'AdaBoost R2 state native passed';stop
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)ncases
 do c=1,ncases
  read(u,*)seed,loss,scenario,weighted,storage,count,rate
  read(u,*)x;read(u,*)y;read(u,*)w;read(u,*)q
  train=csr_from_dense(x);query=csr_from_dense(q)
  model=adaboost_regressor();model%max_depth=3;model%n_estimators=count;model%random_state=seed;model%learning_rate=rate
  select case(loss)
  case(0);model%loss='linear'
  case(1);model%loss='square'
  case(2);model%loss='exponential'
  end select
  call ieee_set_flag(ieee_invalid,.false.);call ieee_set_flag(ieee_divide_by_zero,.false.);call ieee_set_flag(ieee_overflow,.false.)
  if(storage==0)then
   if(weighted==0)then
    call model%fit(x,y)
   else
    call model%fit(x,y,w)
   end if
  else if(storage==1)then
   if(weighted==0)then
    call model%fit(train,y)
   else
    call model%fit(train,y,w)
   end if
  else
   if(weighted==0)then
    call model%fit(csc_from_csr(train),y)
   else
    call model%fit(csc_from_csr(train),y,w)
   end if
  end if
  call compare(real([model%n_estimators_,model%n_features_in_],dp),'fitted metadata')
  call compare(model%estimator_weights_,'estimator weights');call compare(model%estimator_errors_,'estimator errors')
  call compare(model%feature_importances_,'importance')
  prediction=model%predict(q);call compare(prediction,'dense prediction')
  prediction=model%predict(query);call compare(prediction,'CSR prediction')
  values=model%staged_predict(q);call compare(reshape(values,[size(values)]),'dense stages')
  values=model%staged_predict(query);call compare(reshape(values,[size(values)]),'CSR stages')
  do k=1,model%n_estimators_;call tree(model%estimators_(k));end do
  call flags()
 end do
 read(u,*)nmanual
 do c=1,nmanual
  read(u,*)n;allocate(weights(n),manual(4,n));read(u,*)weights;read(u,*)manual
  call manual_model(model,weights,manual)
  prediction=model%predict(reshape([0._dp,1._dp,2._dp,3._dp],[4,1]));call compare(prediction,'manual dense prediction')
  query=csr_from_dense(reshape([0._dp,1._dp,2._dp,3._dp],[4,1]))
  prediction=model%predict(query);call compare(prediction,'manual CSR prediction')
  values=model%staged_predict(reshape([0._dp,1._dp,2._dp,3._dp],[4,1]));call compare(reshape(values,[size(values)]),'manual dense stages')
  values=model%staged_predict(query);call compare(reshape(values,[size(values)]),'manual CSR stages')
  call flags();deallocate(weights,manual)
 end do
 close(u)
 print *,'AdaBoost R2 Source states passed',ncases,nmanual,groups,maximum,nans,infs,zeros
contains
 subroutine compare(actual,name)
  real(dp),intent(in)::actual(:)
  character(*),intent(in)::name
  real(dp),allocatable::expected(:)
  real(dp)::scale,error
  integer::n,j
  read(u,*)n;allocate(expected(n));read(u,*)expected
  if(n/=size(actual))then
   print *,c,seed,loss,scenario,weighted,storage,count,rate,name,n,size(actual)
   error stop 'reference shape mismatch'
  end if
  do j=1,n
   if(ieee_is_nan(expected(j)))then
    call require(ieee_is_nan(actual(j)),name//': expected NaN');nans=nans+1;cycle
   end if
   call require(.not.ieee_is_nan(actual(j)),name//': unexpected NaN')
   if(.not.ieee_is_finite(expected(j)))then
    call require(.not.ieee_is_finite(actual(j)),name//': expected infinity')
    call require(ieee_is_negative(actual(j)).eqv.ieee_is_negative(expected(j)),name//': infinity sign');infs=infs+1;cycle
   end if
   call require(ieee_is_finite(actual(j)),name//': unexpected infinity')
   if(abs(expected(j))<tiny(1._dp).and.abs(actual(j))<tiny(1._dp)) &
     call require(actual(j)==expected(j),name//': subnormal value')
   scale=max(1._dp,abs(expected(j)),abs(actual(j)))
   error=abs(actual(j)/scale-expected(j)/scale);maximum=max(maximum,error)
   if(error>2.e-12_dp)then
    print *,c,seed,loss,scenario,weighted,storage,count,rate,name,j,actual(j),expected(j),error
    error stop 'reference value mismatch'
   end if
   if(expected(j)==0.and.actual(j)==0)then
    call require(ieee_is_negative(actual(j)).eqv.ieee_is_negative(expected(j)),name//': zero sign');zeros=zeros+1
   end if
  end do
  groups=groups+1
 end subroutine
 subroutine tree(model)
  type(decision_tree_regressor),intent(in)::model
  real(dp)::state(model%node_count_,8)
  integer::j
  call compare(real([model%node_count_,model%get_depth(),model%random_state],dp),'tree metadata')
  do j=1,model%node_count_
   state(j,:)=[real(model%nodes_(j)%left,dp),real(model%nodes_(j)%right,dp), &
    real(merge(model%nodes_(j)%feature,-1,model%nodes_(j)%left/=0),dp),model%nodes_(j)%threshold, &
    model%nodes_(j)%impurity,model%nodes_(j)%weighted_n_samples,real(model%nodes_(j)%n_samples,dp),model%nodes_(j)%value]
  end do
  call compare(reshape(state,[size(state)]),'tree state')
 end subroutine
 subroutine manual_model(model,weights,values)
  type(adaboost_regressor),intent(out)::model
  real(dp),intent(in)::weights(:),values(:,:)
  type(decision_tree_regressor)::template
  real(dp)::x(4,1),y(4)
  integer::i,j,leaves(4)
  x(:,1)=[0._dp,1._dp,2._dp,3._dp];y=x(:,1)
  template%max_depth=2;call template%fit(x,y);leaves=template%apply(x)
  model%n_estimators_=size(weights);model%n_features_in_=1;model%estimator_weights_=weights
  allocate(model%estimators_(size(weights)))
  do j=1,size(weights)
   model%estimators_(j)=template
   do i=1,4
    model%estimators_(j)%nodes_(leaves(i))%value=values(i,j)
    model%estimators_(j)%nodes_(leaves(i))%values(1)=values(i,j)
   end do
  end do
 end subroutine
 subroutine flags()
  logical::flag
  call ieee_get_flag(ieee_invalid,flag);call require(.not.flag,'R2 leaves invalid flag clear')
  call ieee_get_flag(ieee_divide_by_zero,flag);call require(.not.flag,'R2 leaves zero-divide flag clear')
  call ieee_get_flag(ieee_overflow,flag);call require(.not.flag,'R2 leaves overflow flag clear')
 end subroutine
 subroutine smoke()
  real(dp)::x(8,1),y(8)
  real(dp),allocatable::p(:),v(:,:)
  integer::j
  x=0;y=[1._dp,3._dp,1._dp,3._dp,1._dp,3._dp,1._dp,3._dp]
  model%n_estimators=5;model%random_state=3;call model%fit(x,y)
  call require(all(ieee_is_nan(model%feature_importances_)),'zero estimator weight gives NaN importance')
  do j=1,8;x(j,1)=j;end do
  model%max_depth=1;model%learning_rate=huge(1._dp);y=abs(sin(x(:,1)))+2
  call model%fit(x,y);p=model%predict(x)
  call require(all(ieee_is_finite(p)).and.all(ieee_is_nan(model%feature_importances_)),'overflowed estimator weights have quiet importance')
  call flags()
 end subroutine
end program
