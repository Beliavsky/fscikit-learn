program test_isotonic_columns
 use sklearn_common,only:dp,require
 use sklearn_isotonic,only:isotonic_regression
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_is_finite
 implicit none
 type(isotonic_regression)::m,owned
 real(dp)::x(8),y(8),fw(8),q(7),truth(7),sw(7),score
 real(dp),allocatable::trained(:),pred(:),expected(:),back(:)
 character(:),allocatable::names(:)
 integer::u,c,cases,inc,xrank,yrank,fitmode,scoremode,bounds,query,workflow,predok,scoreok,n,groups=0,nans=0
 character(512)::arg
 call get_command_argument(1,arg)
 if(len_trim(arg)==0)then
  m%out_of_bounds='clip';call m%fit(reshape([0._dp,1._dp,2._dp],[3,1]),[0._dp,20._dp,2._dp],[1._dp,-1._dp,1._dp])
  pred=m%predict([0._dp,1._dp,2._dp]);call require(all(pred==[0._dp,1._dp,2._dp]),'signed fit weights ignored')
  score=m%score(reshape([0._dp,1._dp,2._dp],[3,1]),reshape(pred,[3,1]),[1._dp,2._dp,1._dp])
  call require(abs(score-1)<1e-14_dp,'weighted column score');print *,'isotonic columns native passed';stop
 end if
 select case(trim(arg))
 case('all_negative','all_zero','fit_width','predict_width','score_width','unfitted_names')
  call guard(trim(arg));error stop 'isotonic guard accepted'
 end select
 open(newunit=u,file=trim(arg),status='old');read(u,*)cases
 do c=1,cases
  read(u,*)inc,xrank,yrank,fitmode,scoremode,bounds,query,workflow,predok,scoreok
  read(u,*)x;read(u,*)y;read(u,*)fw;read(u,*)q;read(u,*)truth;read(u,*)sw
  m=isotonic_regression();m%increasing=inc==0;m%auto_increasing=inc==2
  select case(bounds)
  case(0);m%out_of_bounds='nan'
  case(1);m%out_of_bounds='clip'
  case(2);m%out_of_bounds='raise'
  end select
  if(workflow==1)then
   if(xrank==1)then
    if(fitmode==0)then
     trained=m%fit_transform(x,y)
    else
     trained=m%fit_transform(x,y,fw)
    end if
   else
    if(fitmode==0)then
     trained=m%fit_transform(reshape(x,[8,1]),y)
    else
     trained=m%fit_transform(reshape(x,[8,1]),y,fw)
    end if
   end if
  else
   if(xrank==1)then
    if(fitmode==0)then
     call m%fit(x,y)
    else
     call m%fit(x,y,fw)
    end if
   else
    if(fitmode==0)then
     call m%fit(reshape(x,[8,1]),y)
    else
     call m%fit(reshape(x,[8,1]),y,fw)
    end if
   end if
   trained=m%transform(reshape(x,[8,1]))
  end if
  call check(m%x_thresholds_);call check(m%y_thresholds_)
  call check([m%x_min_,m%x_max_,merge(1._dp,0._dp,m%increasing_)]);call check(trained)
  names=m%get_feature_names_out();call require(size(names)==1.and.names(1)=='isotonicregression0','isotonic names')
  names=m%get_feature_names_out([character(7)::'wrong','number','ignored']);call require(names(1)=='isotonicregression0','ignored input names')
  if(xrank==1)then
   pred=m%predict(q)
  else
   pred=m%predict(reshape(q,[7,1]))
  end if
  call require(predok==1,'Source-rejected isotonic prediction accepted');call check(pred)
  if(xrank==1)then
   if(yrank==1)then
    if(scoremode==0)then
     score=m%score(q,truth)
    else
     score=m%score(q,truth,sw)
    end if
   else
    if(scoremode==0)then
     score=m%score(q,reshape(truth,[7,1]))
    else
     score=m%score(q,reshape(truth,[7,1]),sw)
    end if
   end if
  else
   if(yrank==1)then
    if(scoremode==0)then
     score=m%score(reshape(q,[7,1]),truth)
    else
     score=m%score(reshape(q,[7,1]),truth,sw)
    end if
   else
    if(scoremode==0)then
     score=m%score(reshape(q,[7,1]),reshape(truth,[7,1]))
    else
     score=m%score(reshape(q,[7,1]),reshape(truth,[7,1]),sw)
    end if
   end if
  end if
  call require(scoreok==1,'Source-rejected isotonic score accepted');call check([score])
  owned=m;call m%fit(x+100,y);back=owned%predict([0._dp,1._dp,3._dp,6._dp]);call check(back)
 end do
 close(u);print *,'isotonic columns Source passed',cases,groups,nans
contains
 subroutine check(actual)
  real(dp),intent(in)::actual(:)
  integer::j
  read(u,*)n
  if(allocated(expected))deallocate(expected)
  allocate(expected(n));read(u,*)expected
  call require(size(actual)==n,'isotonic Source shape')
  call require(all(ieee_is_nan(actual).eqv.ieee_is_nan(expected)),'isotonic Source NaN masks')
  do j=1,n
   if(ieee_is_nan(expected(j)))then
    nans=nans+1;cycle
   end if
   call require(ieee_is_finite(actual(j)),'isotonic Source finite result')
   call require(abs(actual(j)-expected(j))<=3e-12_dp*max(1._dp,abs(expected(j))),'isotonic Source value')
  end do
  groups=groups+1
 end subroutine
 subroutine guard(action)
  character(*),intent(in)::action
  type(isotonic_regression)::model
  real(dp)::a(4),b(4)
  real(dp),allocatable::result(:)
  character(:),allocatable::labels(:)
  real(dp)::s
  a=[0._dp,1._dp,2._dp,3._dp];b=a
  select case(action)
  case('all_negative');call model%fit(a,b,[-1._dp,-1._dp,-1._dp,-1._dp])
  case('all_zero');call model%fit(a,b,[0._dp,0._dp,0._dp,0._dp])
  case('fit_width');call model%fit(reshape([a,a],[4,2]),b)
  case('predict_width');call model%fit(a,b);result=model%predict(reshape([a,a],[4,2]))
  case('score_width');call model%fit(a,b);s=model%score(a,reshape([b,b],[4,2]))
  case('unfitted_names');labels=model%get_feature_names_out()
  end select
 end subroutine
end program
