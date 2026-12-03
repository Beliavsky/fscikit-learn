program test_tree_class_weight
  use sklearn_tree,only:decision_tree_classifier,extra_tree_classifier,tree_probability
  use sklearn_class_weight,only:class_weight_map
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan
  implicit none
  class(decision_tree_classifier),allocatable::model,manual
  type(decision_tree_classifier)::saved,guard
  type(tree_probability),allocatable::proba(:),expected(:)
  real(dp)::x(8,2),w(8),effective(8),nan
  real(dp),allocatable::prob(:,:)
  integer::y(8),joint(6,2),i,t,k
  character(24)::mode
  call get_command_argument(1,mode);nan=ieee_value(0._dp,ieee_quiet_nan)
  do i=1,8;x(i,:)=[real(i,dp),real(mod(i,3),dp)];end do
  y=[-7,-7,-7,-7,-7,4,4,19];w=[1._dp,2._dp,0._dp,1._dp,.5_dp,2._dp,1._dp,3._dp]
  if(len_trim(mode)>0)then
    select case(mode)
    case('mode');guard%class_weight='balanced_subsample'
    case('both')
      allocate(guard%class_weight_values,guard%class_weight_values_multi(1))
    case('preset_map');guard%class_weight='balanced';allocate(guard%class_weight_values)
    case('multi_count');allocate(guard%class_weight_values_multi(1));call guard%fit(x,spread(y,2,2))
    case('scalar_multi');allocate(guard%class_weight_values);call guard%fit(x,spread(y,2,2))
    case('single_list');allocate(guard%class_weight_values_multi(1))
    case('unknown_partial')
      allocate(guard%class_weight_values);guard%class_weight_values%labels=[-7,999]
      guard%class_weight_values%weights=[1._dp,2._dp]
    case('duplicate')
      allocate(guard%class_weight_values);guard%class_weight_values%labels=[-7,-7]
      guard%class_weight_values%weights=[1._dp,2._dp]
    case('incomplete')
      allocate(guard%class_weight_values);guard%class_weight_values%labels=[-7]
    case('map_length')
      allocate(guard%class_weight_values);guard%class_weight_values%labels=[-7]
      guard%class_weight_values%weights=[1._dp,2._dp]
    case('sample_nan');w(1)=nan
    case('sample_inf');w(1)=ieee_value(0._dp,ieee_positive_inf)
    case('weight_len');call guard%fit(x,y,w(:3))
    end select
    call guard%fit(x,y,w)
    error stop 'tree class-weight guard unexpectedly returned'
  end if
  do t=0,1
    if(t==0)then
      allocate(decision_tree_classifier::model,manual)
    else
      allocate(extra_tree_classifier::model,manual)
    end if
    model%random_state=7;manual%random_state=7;model%max_features=2;manual%max_features=2
    model%class_weight='balanced'
    effective(:5)=8._dp/15;effective(6:7)=8._dp/6;effective(8)=8._dp/3
    effective=effective*w
    call model%fit(x,y,w);call manual%fit(x,y,effective)
    call same(model,manual,x,'balanced uses original unweighted label frequencies')
    call require(all(model%classes_==[-7,4,19]),'class weights preserve original labels')
    model%class_weight='none';allocate(model%class_weight_values)
    model%class_weight_values%labels=[-7,19];model%class_weight_values%weights=[0._dp,3._dp]
    effective=w;effective(:5)=0;effective(8)=3*w(8)
    call model%fit(x,y,w);call manual%fit(x,y,effective)
    call same(model,manual,x,'partial dictionaries default missing classes to one')
    saved=model;model%class_weight_values%weights=1
    call require(all(saved%class_weight_values%weights==[0._dp,3._dp]),'copied trees own class maps')
    deallocate(model%class_weight_values)
    allocate(model%class_weight_values_multi(2))
    model%class_weight_values_multi(1)%labels=[-7,4]
    model%class_weight_values_multi(1)%weights=[2._dp,.5_dp]
    model%class_weight_values_multi(2)%labels=[4,19]
    model%class_weight_values_multi(2)%weights=[3._dp,0._dp]
    joint(1,:)=[-7,4];joint(2,:)=[-7,19];joint(3,:)=[4,4]
    joint(4,:)=[4,19];joint(5,:)=[19,-7];joint(6,:)=[19,-7]
    call model%fit(x(:6,:),joint);call manual%fit(x(:6,:),joint,[6._dp,0._dp,1.5_dp,0._dp,1._dp,1._dp])
    proba=model%predict_proba_multi(x);expected=manual%predict_proba_multi(x)
    do k=1,2
      call require(maxval(abs(proba(k)%values-expected(k)%values))<1.e-13_dp,'per-output maps multiply by row')
    end do
    deallocate(model%class_weight_values_multi)
    allocate(model%class_weight_values);model%class_weight_values%labels=[-7]
    model%class_weight_values%weights=[nan]
    call model%fit(x,y,w);prob=model%predict_proba(x)
    call require(model%node_count_==1.and.all(ieee_is_nan(prob)),'expanded NaN class weights follow source root')
    deallocate(model,manual)
  end do
  print *,'Standalone tree balanced/maps, multioutput products and IEEE class weights: PASS'
contains
  subroutine same(a,b,query,message)
    class(decision_tree_classifier),intent(in)::a,b
    real(dp),intent(in)::query(:,:)
    character(*),intent(in)::message
    real(dp),allocatable::p(:,:),q(:,:)
    p=a%predict_proba(query);q=b%predict_proba(query)
    call require(a%node_count_==b%node_count_,message)
    call require(all(a%apply(query)==b%apply(query)),message)
    call require(maxval(abs(p-q))<1.e-13_dp,message)
  end subroutine
end program
