program reference_sparse_model_fit_driver
 use sklearn_common,only:dp
 use sklearn_model_selection_features,only:select_from_model
 use sklearn_linear_model,only:linear_regression,ridge,sgd_regressor,sgd_classifier,logistic_regression,perceptron, &
  passive_aggressive_classifier,passive_aggressive_regressor
 use sklearn_naive_bayes,only:multinomial_nb
 use sklearn_sparse,only:csr_matrix
 use sklearn_csc,only:csc_matrix
 use sklearn_feature_extraction,only:feature_string
 implicit none
 type(select_from_model)::m
 class(*),allocatable::base,prototype
 real(dp),allocatable::target(:),weights(:),coefficients(:,:),bias(:)
 logical::matrix
 type(csr_matrix)::rows,z
 type(csc_matrix)::x,back
 type(feature_string),allocatable::names(:),selected_names(:)
 logical,allocatable::mask(:)
 integer,allocatable::before(:),after(:),selected_indices(:)
 integer::u,v,storage,mode,cap,kind,p,n,ns,i,weighted,fitted
 real(dp)::threshold
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 read(u,*)storage,kind,weighted,fitted
 read(u,*)p;allocate(target(p));read(u,*)target
 read(u,*)n;allocate(weights(n));read(u,*)weights
 call configure(base,kind)
 read(u,*)x%n_rows,x%n_cols,n,ns;allocate(x%indptr(ns),x%indices(n),x%data(n))
 read(u,*)x%indptr;read(u,*)x%indices;read(u,*)x%data
 rows%n_rows=x%n_rows;rows%n_cols=x%n_cols;rows%indptr=x%indptr;rows%indices=x%indices;rows%data=x%data
 allocate(names(x%n_cols));do i=1,size(names);names(i)%text='f'//achar(64+i);end do
 call random_seed(size=ns);allocate(before(ns),after(ns));call random_seed(get=before)
 if(kind==8)then;m%importance_getter='callback';m%importance_func=>nb_importance;end if
 if(fitted/=0)then
  if(storage==0)then
   if(weighted/=0)then;call m%fit(rows,target,base,weights,names)
   else;call m%fit(rows,target,base,feature_names=names);end if
  else
   if(weighted/=0)then;call m%fit(x,target,base,weights,names)
   else;call m%fit(x,target,base,feature_names=names);end if
  end if
  allocate(prototype,source=m%estimator_)
 else;allocate(prototype,source=base);end if
 if(storage==0)then
  if(weighted/=0)then;z=m%fit_transform(rows,target,prototype,weights,names)
  else;z=m%fit_transform(rows,target,prototype,feature_names=names);end if
 else
  if(weighted/=0)then;z=m%fit_transform(x,target,prototype,weights,names)
  else;z=m%fit_transform(x,target,prototype,feature_names=names);end if
 end if
 select type(model=>m%estimator_)
 class is(linear_regression);coefficients=reshape(model%coef_,[1,size(model%coef_)]);bias=[model%intercept_]
 class is(logistic_regression);coefficients=model%coef_;bias=model%intercept_
 type is(sgd_regressor);coefficients=reshape(model%coef_,[1,size(model%coef_)]);bias=[model%intercept_]
 type is(sgd_classifier);coefficients=model%coef_;bias=model%intercept_
 type is(perceptron);coefficients=model%coef_;bias=model%intercept_
 type is(passive_aggressive_classifier);coefficients=model%coef_;bias=model%intercept_
 type is(multinomial_nb);coefficients=model%feature_log_prob_;bias=model%class_log_prior_
 end select
 call emit('coefficients',reshape(transpose(coefficients),[size(coefficients)]));call emit('bias',bias)
 mask=m%get_support();call emit('mask',real(merge(1,0,mask),dp))
 call emit('indices',real(m%get_support_indices(),dp));call emit('threshold',[m%threshold_value()])
 call emit('scores',m%feature_importances());call emit_csr('selected',z)
 if(count(mask)>0)then
  if(storage==0)then;back=m%inverse_transform(z)
  else
   ! Reuse the source-shaped CSC input to exercise direct CSC inverse as well.
   block
    use sklearn_csc,only:csc_from_csr
    type(csc_matrix)::columns
    columns=csc_from_csr(z);back=m%inverse_transform(columns)
   end block
  end if
  call emit_csc('inverse',back)
 else
  call emit('inverse_shape',[real(dp)::]);call emit('inverse_ptr',[real(dp)::])
  call emit('inverse_idx',[real(dp)::]);call emit('inverse_data',[real(dp)::])
 end if
 if(.true.)then
  selected_names=m%get_feature_names_out(names);selected_indices=m%get_support_indices()
  call emit('names',real(pack([(i,i=1,size(mask))],mask),dp))
  do i=1,size(selected_names)
   if(selected_names(i)%text/=names(selected_indices(i))%text)error stop 'names mismatch'
  end do
 else;call emit('names',[real(dp)::]);end if
 call emit_csc('input',x);call random_seed(get=after)
 call emit('preserved',real([merge(1,0,all(before==after))],dp))
contains
 subroutine configure(model,k)
  class(*),allocatable,intent(out)::model
  integer,intent(in)::k
  select case(k)
  case(0);allocate(linear_regression::model)
  case(1);allocate(ridge::model)
  case(2);allocate(sgd_regressor::model)
  case(3);allocate(logistic_regression::model)
  case(4);allocate(sgd_classifier::model)
  case(5);allocate(perceptron::model)
  case(6);allocate(passive_aggressive_regressor::model)
  case(7);allocate(passive_aggressive_classifier::model)
  case(8);allocate(multinomial_nb::model)
  end select
  select type(model)
  type is(ridge);model%alpha=.5_dp;model%solver='lsqr';model%tol=1.e-10_dp
  type is(sgd_regressor)
   model%max_iter=5;model%tol=-1;model%random_state=17;model%learning_rate='constant';model%eta0=.01_dp;model%warm_start=.true.
  type is(logistic_regression);model%solver='lbfgs';model%max_iter=200;model%tol=1.e-10_dp;model%warm_start=.true.
  type is(sgd_classifier)
   model%max_iter=5;model%tol=-1;model%random_state=17;model%learning_rate='constant';model%eta0=.01_dp
   model%warm_start=.true.;model%loss='log_loss'
  type is(perceptron);model%max_iter=5;model%tol=-1;model%shuffle=.false.;model%random_state=17;model%warm_start=.true.
  type is(passive_aggressive_regressor)
   model%max_iter=5;model%tol=-1;model%shuffle=.false.;model%random_state=17;model%warm_start=.true.
  type is(passive_aggressive_classifier)
   model%max_iter=5;model%tol=-1;model%shuffle=.false.;model%random_state=17;model%warm_start=.true.
  end select
 end subroutine
 subroutine nb_importance(model,values,matrix)
  class(*),intent(in)::model
  real(dp),allocatable,intent(out)::values(:,:)
  logical,intent(out)::matrix
  matrix=.true.
  select type(model)
  type is(multinomial_nb);values=model%feature_log_prob_
  end select
 end subroutine
 subroutine emit(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:)
  write(v,*)name,size(a);write(v,'(*(es25.16e3,1x))')a
 end subroutine
 subroutine emit_csr(name,a)
  character(*),intent(in)::name
  type(csr_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
 subroutine emit_csc(name,a)
  character(*),intent(in)::name
  type(csc_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
end program
