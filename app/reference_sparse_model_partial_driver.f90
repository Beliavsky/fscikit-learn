program reference_sparse_model_partial_driver
 use sklearn_common,only:dp
 use sklearn_model_selection_features,only:select_from_model
 use sklearn_linear_model,only:sgd_regressor,sgd_classifier,perceptron,passive_aggressive_regressor,passive_aggressive_classifier
 use sklearn_neural_network,only:mlp_classifier,mlp_regressor
 use sklearn_naive_bayes,only:multinomial_nb,bernoulli_nb,complement_nb
 use sklearn_sparse,only:csr_matrix
 use sklearn_csc,only:csc_matrix
 implicit none
 type(select_from_model)::m,primer
 class(*),allocatable::base
 type(csr_matrix)::rows,z
 type(csc_matrix)::x
 real(dp),allocatable::y(:),w(:),values(:,:),bias(:)
 integer,allocatable::classes(:),before(:),after(:)
 logical::matrix
 integer::u,v,kind,mode,weighted,cap_mode,nb,b,storage,include_classes,n,p,ns,i,cap_calls
 character(1024)::path
 character(20)::prefix
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 read(u,*)kind,mode,weighted,cap_mode,nb;call configure(base,kind)
 allocate(m%estimator,source=base);m%importance_getter='callback';m%importance_func=>importance
 cap_calls=0
 if(cap_mode/=0)then
  if(cap_mode==1)then;m%max_features_csr_func=>csr_cap
  else;m%max_features_csc_func=>csc_cap;end if
 end if
 call random_seed(size=ns);allocate(before(ns),after(ns));call random_seed(get=before)
 do b=1,nb
  read(u,*)storage,include_classes
  read(u,*)n;allocate(y(n));read(u,*)y
  read(u,*)n;allocate(w(n));read(u,*)w
  read(u,*)n;allocate(classes(n));read(u,*)classes
  read(u,*)x%n_rows,x%n_cols,n,p;allocate(x%indptr(p),x%indices(n),x%data(n))
  read(u,*)x%indptr;read(u,*)x%indices;read(u,*)x%data
  rows%n_rows=x%n_rows;rows%n_cols=x%n_cols;rows%indptr=x%indptr;rows%indices=x%indices;rows%data=x%data
  if(b==1.and.mode>0)then
   allocate(primer%estimator,source=base)
   call apply(primer,storage,include_classes,weighted/=0.and..not.(mode==2.and.any(kind==[2,3,8,9])))
   deallocate(m%estimator);allocate(m%estimator,source=primer%estimator_)
  end if
  m%prefit=mode==2
  call apply(m,storage,include_classes,weighted/=0)
  write(prefix,'(a,i0,a)')'b',b,'_'
  call importance(m%estimator_,values,matrix)
  call model_bias(m%estimator_,bias)
  call emit(trim(prefix)//'coefficients',reshape(transpose(values),[size(values)]));call emit(trim(prefix)//'bias',bias)
  call emit(trim(prefix)//'scores',m%feature_importances());call emit(trim(prefix)//'threshold',[m%threshold_value()])
  call emit(trim(prefix)//'mask',real(merge(1,0,m%get_support()),dp));call emit(trim(prefix)//'indices',real(m%get_support_indices(),dp))
  call emit(trim(prefix)//'metadata',real([m%n_features_in_,m%max_features_,cap_calls],dp))
  if(storage==0)then;z=m%transform(rows)
  else;z=m%transform(x);end if
  call emit_csr(trim(prefix)//'selected',z);call emit_csc(trim(prefix)//'input',x)
  deallocate(y,w,classes,x%indptr,x%indices,x%data)
 end do
 call random_seed(get=after);call emit('preserved',real([merge(1,0,all(before==after))],dp))
contains
 subroutine apply(selector,format,with_classes,with_weight)
  class(select_from_model),intent(inout)::selector
  integer,intent(in)::format,with_classes
  logical,intent(in)::with_weight
  if(format==0)then
   if(with_classes/=0)then
    if(with_weight)then;call selector%partial_fit(rows,y,sample_weight=w,classes=classes)
    else;call selector%partial_fit(rows,y,classes=classes);end if
   else
    if(with_weight)then;call selector%partial_fit(rows,y,sample_weight=w)
    else;call selector%partial_fit(rows,y);end if
   end if
  else
   if(with_classes/=0)then
    if(with_weight)then;call selector%partial_fit(x,y,sample_weight=w,classes=classes)
    else;call selector%partial_fit(x,y,classes=classes);end if
   else
    if(with_weight)then;call selector%partial_fit(x,y,sample_weight=w)
    else;call selector%partial_fit(x,y);end if
   end if
  end if
 end subroutine
 integer function csr_cap(a)result(k)
  type(csr_matrix),intent(in)::a
  cap_calls=cap_calls+1;k=a%n_cols/2
 end function
 integer function csc_cap(a)result(k)
  type(csc_matrix),intent(in)::a
  cap_calls=cap_calls+1;k=a%n_cols/2
 end function
 subroutine configure(model,k)
  class(*),allocatable,intent(out)::model
  integer,intent(in)::k
  select case(k)
  case(0);allocate(sgd_regressor::model)
  case(1);allocate(sgd_classifier::model)
  case(2);allocate(passive_aggressive_regressor::model)
  case(3);allocate(passive_aggressive_classifier::model)
  case(4);allocate(perceptron::model)
  case(5);allocate(multinomial_nb::model)
  case(6);allocate(bernoulli_nb::model)
  case(7);allocate(complement_nb::model)
  case(8);allocate(mlp_regressor::model)
  case(9);allocate(mlp_classifier::model)
  end select
  select type(model)
  type is(sgd_regressor);model%learning_rate='constant';model%eta0=.01_dp;model%random_state=17;model%shuffle=.false.
  type is(sgd_classifier);model%learning_rate='constant';model%eta0=.01_dp;model%loss='log_loss';model%random_state=17;model%shuffle=.false.
  type is(passive_aggressive_regressor);model%random_state=17;model%shuffle=.false.
  type is(passive_aggressive_classifier);model%random_state=17;model%shuffle=.false.
  type is(perceptron);model%random_state=17;model%shuffle=.false.
  type is(mlp_regressor);model%hidden_layer_sizes=[3];model%random_state=17;model%shuffle=.false.
  type is(mlp_classifier);model%hidden_layer_sizes=[3];model%random_state=17;model%shuffle=.false.
  end select
 end subroutine
 subroutine importance(model,values,matrix)
  class(*),intent(in)::model
  real(dp),allocatable,intent(out)::values(:,:)
  logical,intent(out)::matrix
  matrix=.true.
  select type(model)
  type is(sgd_regressor);values=reshape(model%coef_,[1,size(model%coef_)])
  type is(passive_aggressive_regressor);values=reshape(model%coef_,[1,size(model%coef_)])
  type is(sgd_classifier);values=model%coef_
  type is(passive_aggressive_classifier);values=model%coef_
  type is(perceptron);values=model%coef_
  class is(multinomial_nb);values=model%feature_log_prob_
  type is(mlp_regressor);values=transpose(model%layers_(1)%weights)
  type is(mlp_classifier);values=transpose(model%layers_(1)%weights)
  end select
 end subroutine
 subroutine model_bias(model,bias)
  class(*),intent(in)::model
  real(dp),allocatable,intent(out)::bias(:)
  select type(model)
  type is(sgd_regressor);bias=[model%intercept_]
  type is(passive_aggressive_regressor);bias=[model%intercept_]
  type is(sgd_classifier);bias=model%intercept_
  type is(passive_aggressive_classifier);bias=model%intercept_
  type is(perceptron);bias=model%intercept_
  class is(multinomial_nb);bias=model%class_log_prior_
  type is(mlp_regressor);bias=model%layers_(1)%bias
  type is(mlp_classifier);bias=model%layers_(1)%bias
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
