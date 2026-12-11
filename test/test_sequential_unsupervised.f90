program test_sequential_unsupervised
  use sklearn,only:dp,sequential_feature_selector,kmeans,mini_batch_kmeans,bisecting_kmeans, &
    gaussian_mixture,bayesian_gaussian_mixture,kernel_density,pca,factor_analysis,empirical_covariance, &
    shrunk_covariance,ledoit_wolf,oas,ridge,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr,pipeline
  use sklearn_common,only:require
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_kmeans_composition,only:score_kmeans_storage
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(sequential_feature_selector)::model,copy
  type(kmeans)::km
  type(mini_batch_kmeans)::mini
  type(bisecting_kmeans)::bisect
  type(gaussian_mixture)::gmm
  type(bayesian_gaussian_mixture)::bgmm
  type(kernel_density)::kde
  type(pca)::pc
  type(factor_analysis)::fa
  type(empirical_covariance)::cov
  type(shrunk_covariance)::shrink
  type(ledoit_wolf)::lw
  type(oas)::oa
  type(ridge)::reg
  type(csr_matrix)::a,zs
  type(csc_matrix)::c
  type(pipeline)::chain
  class(*),allocatable::base
  real(dp)::x(36,5),w(36),y(36)
  real(dp),allocatable::z(:,:),before(:,:)
  integer::i,j,kind,calls
  character(32)::mode
  do i=1,36
    do j=1,5;x(i,j)=(sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp))*.4_dp*j;enddo
  enddo
  w=[(.2_dp+mod(i,7)*.3_dp,i=1,36)];y=x(:,2);a=csr_from_dense(x);c=csc_from_csr(a)
  km%n_clusters=2;km%n_init=1;km%random_state=7;km%max_iter=30
  mini%n_clusters=2;mini%n_init=1;mini%random_state=7;mini%max_iter=10;mini%batch_size=12;mini%reassignment_ratio=0
  bisect%n_clusters=2;bisect%n_init=1;bisect%random_state=7;bisect%max_iter=30
  gmm%n_components=2;gmm%covariance_type='diag';gmm%random_state=7;gmm%warm_start=.true.
  bgmm%n_components=2;bgmm%covariance_type='diag';bgmm%random_state=7;bgmm%max_iter=30
  fa%n_components=1;fa%svd_method='lapack';fa%max_iter=30
  model%n_features_to_select=2;model%cv=3
  call get_command_argument(1,mode)
  select case(trim(mode))
  case('requires_y');call model%fit(x,reg);error stop 'supervised target omission accepted'
  case('sparse_density');call model%fit(a,kde);error stop 'sparse density accepted'
  case('fit_weight');call model%fit(x,pc,sample_weight=w);error stop 'PCA fitting weights accepted'
  case('score_weight');call model%fit(x,kde,cv_sample_weight=w);error stop 'KDE scoring weights accepted'
  end select
  do kind=0,11
    select case(kind)
    case(0);allocate(base,source=km)
    case(1);allocate(base,source=mini)
    case(2);allocate(base,source=bisect)
    case(3);allocate(base,source=gmm)
    case(4);allocate(base,source=bgmm)
    case(5);allocate(base,source=kde)
    case(6);allocate(base,source=pc)
    case(7);allocate(base,source=fa)
    case(8);allocate(base,source=cov)
    case(9);allocate(base,source=shrink)
    case(10);allocate(base,source=lw)
    case(11);allocate(base,source=oa)
    end select
    z=model%fit_transform(x,base)
    call require(size(z,2)==2.and.count(model%support_)==2,'target-free estimator selection shape')
    deallocate(base)
  enddo
  call require(.not.allocated(km%cluster_centers_),'target-free caller estimator ownership')
  call gmm%fit(x);before=gmm%means_;call model%fit(x,gmm)
  call require(all(gmm%means_==before),'fitted warm-start prototype remains unchanged')
  call model%fit(x,km);copy=model
  call model%fit(x,y,km);call require(all(model%support_.eqv.copy%support_),'unsupervised default fit ignores supplied target')
  y=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x,y,km)
  call require(all(model%support_.eqv.copy%support_),'unused nonfinite targets are not estimator inputs')
  call model%fit(x,reshape([real(dp)::],[36,0]),km)
  call require(all(model%support_.eqv.copy%support_),'unused empty-output targets are accepted')
  zs=model%fit_transform(c,km,sample_weight=w,cv_sample_weight=w)
  call require(zs%n_cols==2,'compressed target-free weighted fitting')
  model%weighted_score_function=>custom;calls=0;call model%fit(a,km,cv_sample_weight=w)
  call require(calls==27,'target-free weighted callback per candidate/fold')
  nullify(model%weighted_score_function);model%scoring='neg_mean_squared_error'
  call model%fit(x,km);call require(all(model%get_support_indices()==[1,2]),'missing-target scorer NaNs retain first-candidate order')
  model%scoring='auto';allocate(model%estimator,source=km)
  allocate(chain%steps(1));chain%steps(1)%name='select';allocate(chain%steps(1)%model,source=model)
  z=chain%fit_transform(x);call require(size(z,2)==2,'target-free Pipeline transformer')
  print *,'Sequential unsupervised estimators: PASS'
contains
  real(dp)function custom(estimator,x,stored,yr,yi,sample_weight)result(value)
    class(*),intent(in)::estimator
    real(dp),optional,intent(in)::x(:,:),yr(:),sample_weight(:)
    type(csr_matrix),optional,intent(in)::stored
    integer,optional,intent(in)::yi(:)
    type(composition_matrix)::input
    call require(.not.present(yr).and..not.present(yi),'target-free callback omits targets')
    call require(present(sample_weight),'target-free callback receives scoring weights')
    calls=calls+1
    if(present(stored))then
      input%sparse=stored
    else
      input%dense=x
    endif
    value=score_kmeans_storage(estimator,input,sample_weight)
  end function
end program
