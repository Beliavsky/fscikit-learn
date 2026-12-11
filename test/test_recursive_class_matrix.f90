program test_recursive_class_matrix
  use sklearn,only:dp,rfe,rfecv,decision_tree_classifier,random_forest_classifier,ridge_classifier, &
    csr_matrix,csr_from_dense,csc_matrix,csc_from_csr,pipeline,grid_search_cv,param,kfold
  use sklearn_common,only:require
  use sklearn_response_storage,only:matrix_prediction
  use sklearn_matrix_classification,only:classifier_matrix_response
  use sklearn_metrics,only:accuracy_score
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  type(rfe)::model,copy
  type(rfecv)::cv,explicit
  type(decision_tree_classifier)::tree
  type(random_forest_classifier)::forest
  type(ridge_classifier)::ridge
  type(csr_matrix)::a,selected
  type(csc_matrix)::c
  type(matrix_prediction)::prob,logs
  type(pipeline)::chain
  type(grid_search_cv)::search
  type(kfold)::splitter
  real(dp)::x(64,6),w(64),value
  real(dp),allocatable::bad(:,:),prediction(:,:)
  integer::y(64,2),i,j,calls,public_calls
  integer,allocatable::labels(:,:)
  character(32)::mode
  do i=1,64
    do j=1,6;x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp);enddo
  enddo
  y(:,1)=merge(1,0,x(:,2)>0);y(:,2)=merge(1,0,x(:,4)>0)
  w=[(1+mod(i,7)*.2_dp,i=1,64)];a=csr_from_dense(x);c=csc_from_csr(a)
  tree%random_state=7;tree%max_depth=4
  ridge%solver='lsqr';ridge%alpha=.01_dp;ridge%tol=1.e-10_dp
  model%n_features_to_select=2;allocate(model%estimator,source=tree)
  call get_command_argument(1,mode)
  select case(trim(mode))
  case('unfitted');labels=model%predict_classes_matrix(x);error stop 'unfitted class matrix accepted'
  case('fractional');bad=real(y,dp);bad(1,1)=.5_dp;call model%fit(x,bad);error stop 'fractional matrix classes accepted'
  case('shape');call model%fit(x,y(:63,:));error stop 'bad class target rows accepted'
  case('unsupported_response');call model%fit(x,y,ridge);prob=model%predict_response(x,'predict_proba');error stop 'ridge probabilities accepted'
  case('bad_query');call model%fit(x,y);labels=model%predict_classes_matrix(x(:,:5));error stop 'bad query width accepted'
  case('bad_weight');call model%fit(a,y,sample_weight=w(:63));error stop 'bad class weights accepted'
  case('multiclass_score')
    y(:,1)=[(mod(i,3),i=1,64)];call model%fit(x,y);value=model%score(x,y);error stop 'multiclass-multioutput accuracy accepted'
  end select
  selected=model%fit_transform(c,y,sample_weight=w)
  call require(selected%n_cols==2.and.model%is_classifier_.and.model%n_outputs_==2,'classifier matrix shape metadata')
  call require(all(model%get_support_indices()==[2,4]),'multioutput tree importance')
  labels=model%predict_classes_matrix(a);prediction=model%predict_matrix(x)
  call require(all(labels==nint(prediction)).and.model%score(c,y,w)>.95_dp,'matrix classes and weighted subset accuracy')
  prob=model%predict_response(x,'predict_proba');logs=model%predict_response(c,'predict_log_proba')
  call require(allocated(prob%outputs).and.size(prob%outputs)==2,'owned per-output probabilities')
  call require(allocated(prob%classes).and.size(prob%classes)==2,'owned per-output class metadata')
  do j=1,2
    call require(all(prob%classes(j)%values==[0,1]),'per-output class order')
    call require(maxval(abs(exp(logs%outputs(j)%values)-prob%outputs(j)%values))<1.e-13_dp,'per-output log probabilities')
    call require(any(.not.ieee_is_finite(logs%outputs(j)%values)),'zero probabilities retain negative infinity')
  enddo
  copy=model;call model%fit(x,y(:,:1),ridge)
  labels=model%predict_classes_matrix(c);call require(size(labels,2)==1.and.model%score(x,y(:,:1))>.9_dp,'single-column classifier matrix')
  cv%cv=3;cv%step=2;cv%min_features_to_select=1;allocate(cv%estimator,source=tree)
  call cv%fit(a,y)
  explicit=cv;splitter%n_splits=3;explicit%cv_splits=splitter%split(64);call explicit%fit(x,y)
  call require(all(cv%cv_results_%split_test_score==explicit%cv_results_%split_test_score),'multioutput classifier defaults to KFold')
  cv%scoring='f1_micro';call cv%fit(c,y,sample_weight=w,cv_sample_weight=w)
  call require(cv%score(x,y,w)>.9_dp,'multilabel named scoring')
  cv%matrix_score_function=>custom;calls=0;public_calls=0
  call cv%fit(x,y);value=cv%score(a,y)
  call require(calls==12.and.public_calls==1,'classifier matrix callbacks preserve stage/public identity')
  allocate(chain%steps(1));chain%steps(1)%name='select';allocate(chain%steps(1)%model,source=copy)
  call chain%fit(a,y);call require(allocated(chain%classes_multi_),'Pipeline class lists')
  prob=chain%response_matrix(x,'predict_proba');call require(size(prob%outputs)==2,'Pipeline classifier probability lists')
  call require(chain%score(x,y)>.95_dp,'Pipeline classifier matrix score')
  allocate(search%estimator,source=copy);search%cv=3;search%scoring='accuracy'
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
  search%param_grid(1)%axes(1)%name='n_features_to_select';search%param_grid(1)%axes(1)%values=[param(2),param(3)]
  call search%fit(x,real(y,dp));call require(search%score(x,real(y,dp))>.95_dp,'matrix classifier search/refit')
  forest%n_estimators=5;forest%bootstrap=.false.;forest%random_state=7;call forest%set_max_features(1._dp)
  call model%fit(c,y,forest);prob=model%predict_response(a,'predict_proba')
  call require(size(prob%outputs)==2.and.model%score(x,y)>.95_dp,'forest matrix classification')
  call model%fit(a,y,ridge);labels=model%predict_classes_matrix(x)
  call require(model%score(x,y)>.9_dp,'RidgeClassifier multilabel predictions')
  print *,'Recursive matrix classification: PASS'
contains
  real(dp)function custom(base,y,x,stored,sample_weight)result(value)
    class(*),intent(in)::base
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    type(csr_matrix),optional,intent(in)::stored
    real(dp),allocatable::prediction(:,:)
    type(matrix_prediction)::response
    select type(base)
    class is(rfe)
      public_calls=public_calls+1
      if(present(stored))then
        call require(stored%n_cols==6,'public classifier callback keeps original columns');prediction=base%predict_matrix(stored)
      else
        call require(size(x,2)==6,'public classifier callback keeps original columns');prediction=base%predict_matrix(x)
      endif
    class default
      calls=calls+1
      if(present(stored))then
        response=classifier_matrix_response(base,stored,'predict')
      else
        response=classifier_matrix_response(base,x,'predict')
      endif
      prediction=response%values
    end select
    value=accuracy_score(nint(y),nint(prediction),sample_weight=sample_weight)
  end function
end program
