program test_affinity_propagation
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:affinity_propagation,affinity_propagation_result
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(affinity_propagation)::model,other
 type(affinity_propagation_result)::result
 real(dp)::x(12,2),s(12,12),original(12,12)
 integer,allocatable::labels(:),seed_before(:),seed_after(:)
 integer::i,j,nseed
 character(40)::operation
 do i=1,12
  x(i,:)=[sin(real(i,dp)),real(i/6,dp)*3]
 end do
 do i=1,12
  do j=1,12
   s(i,j)=-sum((x(i,:)-x(j,:))**2)
  end do
 end do
 original=s;call get_command_argument(1,operation)
 if(len_trim(operation)>0)then
  select case(trim(operation))
  case('preference_width');model%preference_values=[1._dp,2._dp]
  case('preference_empty');allocate(model%preference_values(0))
  case('preference_nonfinite');model%preference_values=[ieee_value(0._dp,ieee_quiet_nan)]
  case('damping_low');model%damping=.49_dp
  case('damping_high');model%damping=1
  case('damping_nonfinite');model%damping=ieee_value(0._dp,ieee_quiet_nan)
  case('max_iter');model%max_iter=0
  case('convergence_iter');model%convergence_iter=0
  case('seed');model%random_state=-1
  case('affinity');model%affinity='unknown'
  case('unfitted_predict');labels=model%predict(x)
  case('nonsquare');model%affinity='precomputed';call model%fit(x)
  case('query_width');call model%fit(x);labels=model%predict(x(:,:1))
  case('precomputed_predict');model%affinity='precomputed';call model%fit(s);labels=model%predict(s)
  case default;call require(.false.,'unknown affinity test operation')
  end select
  call model%fit(x)
  call require(.false.,'invalid affinity operation unexpectedly accepted')
 end if
 model%random_state=42;model%preference_values=[(-2._dp+real(i,dp)/10,i=1,12)]
 call random_seed(size=nseed);allocate(seed_before(nseed),seed_after(nseed));call random_seed(get=seed_before)
 call model%fit(x);call random_seed(get=seed_after)
 call require(all(seed_before==seed_after),'affinity fitting leaves global Fortran RNG unchanged')
 call require(model%n_features_in_==2,'affinity fitted feature metadata')
 other=model;other%affinity='precomputed';call other%fit(original)
 result=affinity_propagation(s,model%preference_values,random_state=42)
 call require(all(s==original),'functional affinity preserves caller similarities')
 call require(result%n_iter==other%n_iter_,'functional affinity iteration counter')
 call require(all(result%labels==other%labels_),'functional vector preference labels')
 call require(all(result%cluster_centers_indices==other%cluster_centers_indices_),'functional exemplars')
 result%labels=-99
 call require(all(other%labels_>=0),'functional result arrays are owned')
 model=affinity_propagation();other=model;model%preference=-2;other%preference_values=[-2._dp]
 call model%fit(x);call other%fit(x)
 call require(all(model%labels_==other%labels_).and.model%n_iter_==other%n_iter_,'length-one preference broadcasts')
 s=-1;do i=1,12;s(i,i)=0;end do
 model%affinity='precomputed';model%preference_values=[10._dp,(-10._dp,i=2,12)]
 call model%fit(s)
 call require(model%n_iter_>0,'unequal preferences bypass equal-similarity shortcut')
 model=affinity_propagation();model%affinity='precomputed';model%preference=2;call model%fit(s)
 call require(size(model%cluster_centers_indices_)==12.and.model%n_iter_==0,'equal high preferences produce all exemplars')
 result=affinity_propagation(s,huge(1._dp))
 call require(size(result%cluster_centers_indices)==12,'functional explicit huge preference is distinct from omitted preference')
 model=affinity_propagation();model%preference=-1.e9_dp;model%max_iter=1;call model%fit(x)
 call require(size(model%cluster_centers_indices_)==0.and.all(model%labels_==-1),'nonconverged affinity with no exemplars')
 labels=model%predict(x);call require(all(labels==-1),'no-exemplar predictions')
 print *,'seeded affinity propagation tests passed'
end program
