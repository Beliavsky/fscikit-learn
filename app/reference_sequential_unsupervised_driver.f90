program reference_sequential_unsupervised_driver
  use sklearn,only:dp,sequential_feature_selector,kmeans,mini_batch_kmeans,bisecting_kmeans,gaussian_mixture, &
    bayesian_gaussian_mixture,kernel_density,pca,factor_analysis,empirical_covariance,shrunk_covariance, &
    ledoit_wolf,oas,graphical_lasso,graphical_lasso_cv,min_cov_det,pipeline,standard_scaler, &
    csr_matrix,csr_from_dense,csc_matrix,csc_from_csr,kfold
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_sequential_unsupervised,only:selection_unsupervised_fit
  use sklearn_common,only:require
  implicit none
  type(sequential_feature_selector)::model
  type(kmeans)::km
  type(mini_batch_kmeans)::mini
  type(bisecting_kmeans)::bisect
  type(gaussian_mixture)::gmm
  type(bayesian_gaussian_mixture)::bgmm
  type(kernel_density)::kde
  type(pca)::pc
  type(factor_analysis)::fa
  type(empirical_covariance)::cov
  type(shrunk_covariance)::shrunk
  type(ledoit_wolf)::lw
  type(oas)::oa
  type(graphical_lasso)::gl
  type(graphical_lasso_cv)::glcv
  type(min_cov_det)::mcd
  type(pipeline)::chain,inner
  type(standard_scaler)::scaler
  type(composition_matrix)::data,mapped
  type(kfold)::kf
  type(csr_matrix)::a,selected
  type(csc_matrix)::c
  class(*),allocatable::base
  real(dp),allocatable::x(:,:),y(:,:),w(:),v(:),fit_weight(:),score_weight(:),z(:,:),inverse(:,:)
  integer::n,p,kind,storage,backward,mode,target_kind,score_kind,weights,plan,role,pretrained,unit,out,i,calls
  character(1024)::input,output
  call get_command_argument(1,input);call get_command_argument(2,output)
  open(newunit=unit,file=trim(input),status='old')
  read(unit,*)n,p,kind,storage,backward,mode,target_kind,score_kind,weights,plan,role,pretrained
  allocate(x(n,p),y(n,2),w(n),v(n))
  do i=1,n;read(unit,*)x(i,:);enddo
  do i=1,n;read(unit,*)y(i,:);enddo
  read(unit,*)w;read(unit,*)v;close(unit)
  km%n_clusters=2;km%n_init=1;km%random_state=7;km%max_iter=30
  mini%n_clusters=2;mini%n_init=1;mini%random_state=7;mini%max_iter=10;mini%batch_size=12
  mini%init_size=18;mini%reassignment_ratio=0
  bisect%n_clusters=2;bisect%n_init=1;bisect%random_state=7;bisect%max_iter=30
  gmm%n_components=2;gmm%covariance_type='diag';gmm%random_state=7;gmm%max_iter=30;gmm%warm_start=.true.
  bgmm%n_components=2;bgmm%covariance_type='diag';bgmm%random_state=7;bgmm%max_iter=30;bgmm%warm_start=.true.
  kde%bandwidth=.8_dp;pc%svd_solver='full';fa%n_components=1;fa%svd_method='lapack';fa%max_iter=30
  gl%alpha=.1_dp;gl%max_iter=30;glcv%alphas=[.1_dp,.3_dp];glcv%cv=2;glcv%max_iter=30;mcd%random_state=7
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
  case(9);allocate(base,source=shrunk)
  case(10);allocate(base,source=lw)
  case(11);allocate(base,source=oa)
  case(12);allocate(base,source=gl)
  case(13);allocate(base,source=glcv)
  case(14);allocate(base,source=mcd)
  case(15)
    allocate(inner%steps(2));inner%steps(1)%name='scale';allocate(inner%steps(1)%model,source=scaler)
    inner%steps(2)%name='cluster';allocate(inner%steps(2)%model,source=km);allocate(base,source=inner)
  end select
  a=csr_from_dense(x);c=csc_from_csr(a);data%dense=x
  if(pretrained/=0)call selection_unsupervised_fit(base,data)
  allocate(model%estimator,source=base);model%cv=3;model%n_features_to_select=2
  if(backward/=0)model%direction='backward'
  select case(mode)
  case(1);model%n_features_to_select=0
  case(2);call model%set_n_features_to_select(.6_dp)
  case(3);model%n_features_to_select=0;model%use_tol=.true.;model%tol=.01_dp
  case(4);call model%set_n_features_to_select(1._dp)
  end select
  if(plan/=0)then
    kf%n_splits=3;model%cv_splits=kf%split(n);model%cv_splits=model%cv_splits([3,1,3,2])
  endif
  if(btest(weights,0))fit_weight=w
  if(btest(weights,1))score_weight=v
  select case(score_kind)
  case(1)
    if(target_kind>=2)then
      model%matrix_score_function=>matrix_custom
    else
      model%weighted_score_function=>vector_custom
    endif
  case(2);model%scoring='neg_mean_squared_error'
  case(3);model%scoring='adjusted_rand_score'
  case(4);model%scoring='neg_log_loss'
  end select
  calls=0
  if(role/=0)then
    allocate(chain%steps(1));chain%steps(1)%name='select';allocate(chain%steps(1)%model,source=model)
    if(storage==0)then
      z=chain%fit_transform(x)
    else
      mapped=chain%fit_transform_mixed(a);z=mapped%sparse%to_dense()
    endif
    select type(fitted=>chain%steps(1)%model)
    type is(sequential_feature_selector);model=fitted
    end select
  else
    select case(storage)
    case(0)
      select case(target_kind)
      case(0);z=model%fit_transform(x,sample_weight=fit_weight,cv_sample_weight=score_weight)
      case(1);z=model%fit_transform(x,y(:,1),sample_weight=fit_weight,cv_sample_weight=score_weight)
      case(2);z=model%fit_transform(x,y(:,:1),sample_weight=fit_weight,cv_sample_weight=score_weight)
      case(5);z=model%fit_transform(x,y(:,:0),sample_weight=fit_weight,cv_sample_weight=score_weight)
      case default;z=model%fit_transform(x,y,sample_weight=fit_weight,cv_sample_weight=score_weight)
      end select
    case(1,2)
      call fit_sparse()
      z=selected%to_dense()
    end select
  endif
  inverse=model%inverse_transform(z)
  open(newunit=out,file=trim(output),status='replace');write(out,*)model%n_features_to_select_,calls
  write(out,*)merge(1,0,model%get_support())
  do i=1,n;write(out,'(*(es26.17e3,1x))')z(i,:);enddo
  do i=1,n;write(out,'(*(es26.17e3,1x))')inverse(i,:);enddo
  close(out)
contains
  subroutine fit_sparse()
    if(storage==1)then
      select case(target_kind)
      case(0);selected=model%fit_transform(a,sample_weight=fit_weight,cv_sample_weight=score_weight)
      case(1);selected=model%fit_transform(a,y(:,1),sample_weight=fit_weight,cv_sample_weight=score_weight)
      case(2);selected=model%fit_transform(a,y(:,:1),sample_weight=fit_weight,cv_sample_weight=score_weight)
      case(5);selected=model%fit_transform(a,y(:,:0),sample_weight=fit_weight,cv_sample_weight=score_weight)
      case default;selected=model%fit_transform(a,y,sample_weight=fit_weight,cv_sample_weight=score_weight)
      end select
    else
      select case(target_kind)
      case(0);selected=model%fit_transform(c,sample_weight=fit_weight,cv_sample_weight=score_weight)
      case(1);selected=model%fit_transform(c,y(:,1),sample_weight=fit_weight,cv_sample_weight=score_weight)
      case(2);selected=model%fit_transform(c,y(:,:1),sample_weight=fit_weight,cv_sample_weight=score_weight)
      case(5);selected=model%fit_transform(c,y(:,:0),sample_weight=fit_weight,cv_sample_weight=score_weight)
      case default;selected=model%fit_transform(c,y,sample_weight=fit_weight,cv_sample_weight=score_weight)
      end select
    endif
  end subroutine
  real(dp)function vector_custom(estimator,x,stored,yr,yi,sample_weight)result(value)
    class(*),intent(in)::estimator
    real(dp),optional,intent(in)::x(:,:),yr(:),sample_weight(:)
    type(csr_matrix),optional,intent(in)::stored
    integer,optional,intent(in)::yi(:)
    real(dp),allocatable::design(:,:),terms(:)
    calls=calls+1
    if(present(stored))then
      design=stored%to_dense()
    else
      design=x
    endif
    terms=sum(design*design,dim=2)
    if(present(sample_weight))then
      value=-sum(terms*sample_weight)/sum(sample_weight)
    else
      value=-sum(terms)/size(terms)
    endif
  end function
  real(dp)function matrix_custom(estimator,y,x,stored,sample_weight)result(value)
    class(*),intent(in)::estimator
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    type(csr_matrix),optional,intent(in)::stored
    value=vector_custom(estimator,x,stored,sample_weight=sample_weight)
  end function
end program
