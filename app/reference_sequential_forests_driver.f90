program reference_sequential_forests_driver
  use sklearn,only:dp,sequential_feature_selector,random_forest_regressor,random_forest_classifier, &
    extra_trees_regressor,extra_trees_classifier,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr,kfold,pipeline
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_recursive_bases,only:recursive_regression,recursive_labels
  use sklearn_matrix_regression,only:predict_matrix_regressor
  use sklearn_matrix_classification,only:classifier_matrix_response
  use sklearn_response_storage,only:matrix_prediction
  use sklearn_metrics,only:mean_squared_error,accuracy_score
  implicit none
  type(sequential_feature_selector)::model
  type(pipeline)::chain
  type(composition_matrix)::mixed
  type(random_forest_regressor)::fr
  type(random_forest_classifier)::fc
  type(extra_trees_regressor)::er
  type(extra_trees_classifier)::ec
  type(kfold)::kf
  type(csr_matrix)::a,selected
  type(csc_matrix)::c
  class(*),allocatable::base
  real(dp),allocatable::x(:,:),y(:,:),z(:,:),inverse(:,:),w(:),v(:),fit_weight(:),score_weight(:)
  integer::n,p,k,kind,storage,backward,mode,callback,plan,unit,out,i,calls,matrix,weighted,role,nan_mode,criterion_mode
  character(1024)::input,output
  call get_command_argument(1,input);call get_command_argument(2,output)
  open(newunit=unit,file=trim(input),status='old')
  read(unit,*)n,p,k,kind,storage,backward,mode,callback,plan,matrix,weighted,role,nan_mode,criterion_mode
  read(unit,'(a)')model%scoring
  allocate(x(n,p),y(n,k))
  do i=1,n;read(unit,*)y(i,:);enddo
  do i=1,n;read(unit,*)x(i,:);enddo
  allocate(w(n),v(n));read(unit,*)w;read(unit,*)v
  if(btest(weighted,0))fit_weight=w
  if(btest(weighted,1))score_weight=v
  close(unit)
  fr%n_estimators=3;fc%n_estimators=3;er%n_estimators=3;ec%n_estimators=3
  fr%random_state=7;fc%random_state=7;er%random_state=7;ec%random_state=7
  fr%max_depth=3;fc%max_depth=3;er%max_depth=3;ec%max_depth=3
  call fr%set_max_features(1._dp);call fc%set_max_features(1._dp)
  call er%set_max_features(1._dp);call ec%set_max_features(1._dp)
  call fr%set_bootstrap(mode/=0);call fc%set_bootstrap(mode/=0)
  call er%set_bootstrap(mode/=0);call ec%set_bootstrap(mode/=0)
  if(criterion_mode==1)then
    fr%criterion='absolute_error';er%criterion='absolute_error'
  endif
  select case(kind)
  case(0);allocate(base,source=fr)
  case(1);allocate(base,source=fc)
  case(2);allocate(base,source=er)
  case(3);allocate(base,source=ec)
  end select
  model%cv=3;model%n_features_to_select=2
  if(backward/=0)model%direction='backward'
  if(plan/=0)then
    kf%n_splits=3;model%cv_splits=kf%split(n)
    model%cv_splits=model%cv_splits([3,1,3,2])
  endif
  calls=0
  if(callback/=0)then
    if(matrix/=0)then
      model%matrix_score_function=>custom
    else
      model%weighted_score_function=>vector_custom
    endif
  endif
  a=csr_from_dense(x);c=csc_from_csr(a)
  if(role/=0)then
    allocate(model%estimator,source=base);allocate(chain%steps(1));chain%steps(1)%name='select'
    allocate(chain%steps(1)%model,source=model)
    if(storage==0)then
      if(matrix/=0)then
        if(role==1)then
          call chain%fit(x,y,sample_weight=fit_weight);mixed=chain%transform_mixed(x)
        else
          mixed=chain%fit_transform_mixed(x,y,sample_weight=fit_weight)
        endif
      else
        if(role==1)then
          call chain%fit(x,y(:,1),sample_weight=fit_weight);mixed=chain%transform_mixed(x)
        else
          mixed=chain%fit_transform_mixed(x,y(:,1),sample_weight=fit_weight)
        endif
      endif
      z=mixed%dense
    else
      if(matrix/=0)then
        if(role==1)then
          call chain%fit(a,y,sample_weight=fit_weight);mixed=chain%transform_mixed(a)
        else
          mixed=chain%fit_transform_mixed(a,y,sample_weight=fit_weight)
        endif
      else
        if(role==1)then
          call chain%fit(a,y(:,1),sample_weight=fit_weight);mixed=chain%transform_mixed(a)
        else
          mixed=chain%fit_transform_mixed(a,y(:,1),sample_weight=fit_weight)
        endif
      endif
      z=mixed%sparse%to_dense()
    endif
    select type(fitted=>chain%steps(1)%model)
    type is(sequential_feature_selector);model=fitted
    end select
  else
    select case(storage)
    case(0)
      if(matrix/=0)then
        z=model%fit_transform(x,y,base,fit_weight,score_weight)
      else
        z=model%fit_transform(x,y(:,1),base,fit_weight,score_weight)
      endif
    case(1)
      if(matrix/=0)then
        selected=model%fit_transform(a,y,base,fit_weight,score_weight)
      else
        selected=model%fit_transform(a,y(:,1),base,fit_weight,score_weight)
      endif
      z=selected%to_dense()
    case(2)
      if(matrix/=0)then
        selected=model%fit_transform(c,y,base,fit_weight,score_weight)
      else
        selected=model%fit_transform(c,y(:,1),base,fit_weight,score_weight)
      endif
      z=selected%to_dense()
    end select
  endif
  inverse=model%inverse_transform(z)
  open(newunit=out,file=trim(output),status='replace')
  write(out,*)model%n_features_to_select_,calls
  write(out,*)merge(1,0,model%get_support())
  do i=1,n;write(out,'(*(es26.17e3,1x))')z(i,:);enddo
  do i=1,n;write(out,'(*(es26.17e3,1x))')inverse(i,:);enddo
  close(out)
contains
  real(dp)function vector_custom(estimator,x,stored,yr,yi,sample_weight)result(value)
    class(*),intent(in)::estimator
    real(dp),optional,intent(in)::x(:,:),yr(:),sample_weight(:)
    type(csr_matrix),optional,intent(in)::stored
    integer,optional,intent(in)::yi(:)
    calls=calls+1
    if(present(yi))then
      value=accuracy_score(yi,recursive_labels(estimator,x,stored),sample_weight=sample_weight)
    else
      value=-mean_squared_error(yr,recursive_regression(estimator,x,stored),sample_weight=sample_weight)
    endif
  end function
  real(dp)function custom(estimator,y,x,stored,sample_weight)result(value)
    class(*),intent(in)::estimator
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    type(csr_matrix),optional,intent(in)::stored
    real(dp),allocatable::prediction(:,:)
    type(matrix_prediction)::response
    calls=calls+1
    if(any(kind==[1,3]))then
      if(present(stored))then
        response=classifier_matrix_response(estimator,stored,'predict')
      else
        response=classifier_matrix_response(estimator,x,'predict')
      endif
      value=accuracy_score(nint(y),nint(response%values),sample_weight=sample_weight)
    else
      if(present(stored))then
        prediction=predict_matrix_regressor(estimator,stored)
      else
        prediction=predict_matrix_regressor(estimator,x)
      endif
      value=-mean_squared_error(y,prediction,sample_weight=sample_weight)
    endif
  end function
end program
