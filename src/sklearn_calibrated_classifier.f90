! Adapted from sklearn 1.6.1 calibration.py; retained BSD attribution in
! THIRD_PARTY_NOTICES.md and LICENSES/scikit-learn-COPYING.
module sklearn_calibrated_classifier
  use sklearn_calibration_bases,only:calibration_base_supported,calibration_base_train,calibration_base_classes, &
    calibration_base_response
  use sklearn_base_dispatch,only:base_decision
  use sklearn_transformer_protocol,only:dense_transformer
  use sklearn_pairwise_protocol,only:component_pairwise
  use sklearn_common, only: dp,require,unique_labels,label_index
  use sklearn_resampling,only:index_split
  use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_classifier
  use sklearn_classic_gradient_boosting,only:gradient_boosting_classifier,reset_boosting_fit
  use sklearn_sgd_clone,only:reset_sgd_fit
  use sklearn_metrics, only: accuracy_score
  use sklearn_linear_model, only: logistic_regression
  use sklearn_naive_bayes, only: gaussian_nb,categorical_nb,multinomial_nb
  use sklearn_neighbors, only: kneighbors_classifier
  use sklearn_svm,only:svc,nu_svc
  use sklearn_nu_classification,only:reset_nu_svc_fit
  use sklearn_isotonic, only: isotonic_regression
  use sklearn_frozen, only: frozen_estimator
  use sklearn_sparse,only:csr_matrix
  use sklearn_libsvm_sparse,only:sparse_rows
  use sklearn_sparse_indexing,only:csr_columns
  use sklearn_ieee_math,only:ieee_argmax
  use sklearn_boosting_loss,only:numpy_sum=>boosting_sum
  use sklearn_kernel_dispatch,only:kernel_blas_inner_product
  use lbfgsb_module,only:setulb
  use,intrinsic::iso_c_binding,only:c_double
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  implicit none
  private
  public :: calibrated_classifier_cv
  ! Borrowed only during a public call; no dense conversion of sparse features.
  type :: feature_view
    real(dp),pointer::dense(:,:)=>null()
    type(csr_matrix),pointer::sparse=>null()
    integer::n_rows=0,n_cols=0
  end type
  type :: calibration_map
    real(dp) :: a_=0,b_=0
    logical :: isotonic_=.false.
    type(isotonic_regression) :: isotonic_model_
  end type
  type :: calibrated_pair
    class(*), allocatable :: estimator_
    type(calibration_map), allocatable :: calibrators_(:)
    integer,allocatable::class_indices_(:)
  end type
  type :: calibrated_classifier_cv
    character(8) :: method='sigmoid'
    integer :: cv=5,n_features_in_=0
    logical :: ensemble=.true.,prefit=.false.
    integer, allocatable :: classes_(:),fold_id_(:)
    type(index_split),allocatable::cv_splits(:),cv_splits_(:)
    type(calibrated_pair), allocatable :: calibrated_classifiers_(:)
    logical, private :: fitted_=.false.
  contains
    procedure,private::fit_dense,fit_csr
    generic::fit=>fit_dense,fit_csr
    procedure,private::proba_dense,proba_csr
    generic::predict_proba=>proba_dense,proba_csr
    procedure,private::predict_dense,predict_csr
    generic::predict=>predict_dense,predict_csr
    procedure,private::score_dense,score_csr
    generic::score=>score_dense,score_csr
  end type
interface
    function calibration_log1p(x)bind(C,name='log1p')result(value)
      import c_double
      real(c_double),value::x
      real(c_double)::value
    end function
  end interface
contains
  recursive function dense_features(x)result(view)
    real(dp),target,intent(in)::x(:,:)
    type(feature_view)::view
    view%dense=>x;view%n_rows=size(x,1);view%n_cols=size(x,2)
  end function
  recursive function sparse_features(x)result(view)
    type(csr_matrix),target,intent(in)::x
    type(feature_view)::view
    view%sparse=>x;view%n_rows=x%n_rows;view%n_cols=x%n_cols
  end function
  recursive subroutine fit_dense(self,x,y,estimator,sample_weight)
    class(calibrated_classifier_cv),intent(inout)::self
    real(dp),target,intent(in)::x(:,:)
    integer,intent(in)::y(:)
    class(*),intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:)
    call calibrated_fit(self,dense_features(x),y,estimator,sample_weight)
  end subroutine
  recursive subroutine fit_csr(self,x,y,estimator,sample_weight)
    class(calibrated_classifier_cv),intent(inout)::self
    type(csr_matrix),target,intent(in)::x
    integer,intent(in)::y(:)
    class(*),intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:)
    call calibrated_fit(self,sparse_features(x),y,estimator,sample_weight)
  end subroutine
  recursive function proba_dense(self,x)result(prob)
    class(calibrated_classifier_cv),intent(in)::self
    real(dp),target,intent(in)::x(:,:)
    real(dp),allocatable::prob(:,:)
    prob=calibrated_proba(self,dense_features(x))
  end function
  recursive function proba_csr(self,x)result(prob)
    class(calibrated_classifier_cv),intent(in)::self
    type(csr_matrix),target,intent(in)::x
    real(dp),allocatable::prob(:,:)
    prob=calibrated_proba(self,sparse_features(x))
  end function
  recursive function predict_dense(self,x)result(labels)
    class(calibrated_classifier_cv),intent(in)::self
    real(dp),target,intent(in)::x(:,:)
    integer::labels(size(x,1))
    real(dp),allocatable::prob(:,:)
    integer::i
    prob=self%predict_proba(x)
    do i=1,size(x,1)
      labels(i)=self%classes_(ieee_argmax(prob(i,:)))
    end do
  end function
  recursive function predict_csr(self,x)result(labels)
    class(calibrated_classifier_cv),intent(in)::self
    type(csr_matrix),target,intent(in)::x
    integer::labels(x%n_rows)
    real(dp),allocatable::prob(:,:)
    integer::i
    prob=self%predict_proba(x)
    do i=1,x%n_rows
      labels(i)=self%classes_(ieee_argmax(prob(i,:)))
    end do
  end function
  recursive real(dp)function score_dense(self,x,y,sample_weight)result(value)
    class(calibrated_classifier_cv),intent(in)::self
    real(dp),target,intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=accuracy_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  recursive real(dp)function score_csr(self,x,y,sample_weight)result(value)
    class(calibrated_classifier_cv),intent(in)::self
    type(csr_matrix),target,intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=accuracy_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  recursive logical function pairwise_estimator(model)result(pairwise)
    class(*),intent(in)::model
    pairwise=component_pairwise(model)
  end function
  recursive subroutine subset_features(x,rows,dense,stored,view,columns)
    type(feature_view),intent(in)::x
    integer,intent(in)::rows(:)
    integer,optional,intent(in)::columns(:)
    real(dp),allocatable,target,intent(out)::dense(:,:)
    type(csr_matrix),target,intent(out)::stored
    type(feature_view),intent(out)::view
    if(associated(x%sparse))then
      stored=sparse_rows(x%sparse,rows)
      if(present(columns))stored=csr_columns(stored,columns,'calibration pairwise')
      view=sparse_features(stored)
    else
      if(present(columns))then
        dense=x%dense(rows,columns)
      else
        dense=x%dense(rows,:)
      end if
      view=dense_features(dense)
    end if
  end subroutine
  recursive logical function has_margin(model) result(available)
    class(*), intent(in) :: model
    available=.true.
    select type(model)
    type is(svc)
    type is(nu_svc)
    type is(hist_gradient_boosting_classifier)
    type is(gradient_boosting_classifier)
    class is(logistic_regression)
    type is(frozen_estimator)
      available=model%has_method('decision_function')
    class is(dense_transformer)
      available=model%bridge_supports('decision_function')
    class default
      available=base_decision(model)
    end select
  end function
  recursive subroutine check_x(x)
    type(feature_view),intent(in)::x
    if(associated(x%sparse))call x%sparse%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'X must be nonempty')
  end subroutine
  recursive subroutine check_xy(x,n)
    type(feature_view),intent(in)::x
    integer, intent(in) :: n
    call check_x(x);call require(x%n_rows==n,'X and y sample counts differ')
  end subroutine
  recursive subroutine fit_base(model,x,y,sample_weight)
    class(*), intent(inout) :: model
    type(feature_view),intent(in)::x
    integer, intent(in) :: y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    if(associated(x%sparse))then
      select type(model)
      type is(svc);call model%fit(x%sparse,y,sample_weight)
      type is(nu_svc);call reset_nu_svc_fit(model);call model%fit(x%sparse,y,sample_weight)
      class is(logistic_regression);call reset_sgd_fit(model);call model%fit(x%sparse,y,sample_weight)
      class is(multinomial_nb);call model%fit(x%sparse,y,sample_weight)
      type is(kneighbors_classifier);call model%fit(x%sparse,y)
      class default;call calibration_base_train(model,stored=x%sparse,y=y,sample_weight=sample_weight)
      end select
      return
    end if
    select type(model)
    type is(svc)
      call model%fit(x%dense,y,sample_weight)
    type is(nu_svc)
      call reset_nu_svc_fit(model);call model%fit(x%dense,y,sample_weight)
    type is(hist_gradient_boosting_classifier)
      call reset_sgd_fit(model);call model%fit(x%dense,y,sample_weight)
    type is(gradient_boosting_classifier)
      call reset_boosting_fit(model);call model%fit(x%dense,y,sample_weight)
    type is(frozen_estimator)
      call model%fit(x%dense,y,sample_weight)
    class is(logistic_regression)
      call reset_sgd_fit(model);call model%fit(x%dense,y,sample_weight)
    type is(categorical_nb)
      call model%fit(x%dense,y,sample_weight)
    class is(multinomial_nb)
      call model%fit(x%dense,y,sample_weight)
    type is(gaussian_nb)
      call model%fit(x%dense,y,sample_weight)
    type is(kneighbors_classifier)
      call model%fit(x%dense,y)
    class default
      call calibration_base_train(model,x=x%dense,y=y,sample_weight=sample_weight)
    end select
  end subroutine

  recursive function base_labels(model) result(labels)
    class(*), intent(in) :: model
    integer, allocatable :: labels(:)
    select type(model)
    type is(svc)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted');labels=model%classes_
    type is(nu_svc)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted');labels=model%classes_
    type is(hist_gradient_boosting_classifier)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    type is(gradient_boosting_classifier)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    type is(frozen_estimator)
      labels=model%get_classes()
    class is(logistic_regression)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    type is(categorical_nb)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    class is(multinomial_nb)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    type is(gaussian_nb)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    type is(kneighbors_classifier)
      call require(allocated(model%classes_),'prefit calibration estimator is not fitted')
      labels=model%classes_
    class default
      labels=calibration_base_classes(model)
    end select
  end function

  recursive function response(model,x,raw_cv,method) result(values)
    class(*), intent(in) :: model
    type(feature_view),intent(in)::x
    logical, optional, intent(in) :: raw_cv
    character(*),optional,intent(in)::method
    logical :: raw
    real(dp), allocatable :: values(:,:),prob(:,:)
    integer, allocatable :: labels(:)
    type(kneighbors_classifier)::neighbor_copy
    labels=base_labels(model);raw=.false.;if(present(raw_cv)) raw=raw_cv
    if(associated(x%sparse))then
      select type(model)
      type is(svc);values=model%decision_function(x%sparse)
      type is(nu_svc);values=model%decision_function(x%sparse)
      class is(logistic_regression);values=model%decision_function(x%sparse)
      class is(multinomial_nb);prob=model%predict_proba(x%sparse)
      type is(kneighbors_classifier)
        neighbor_copy=model;prob=neighbor_copy%predict_proba(x%sparse)
      class default
        if(has_margin(model))then
          values=calibration_base_response(model,stored=x%sparse,calibration_method=method)
        else
          prob=calibration_base_response(model,stored=x%sparse,calibration_method=method)
        endif
      end select
    else
    select type(model)
    type is(svc)
      values=model%decision_function(x%dense)
    type is(nu_svc)
      values=model%decision_function(x%dense)
    type is(hist_gradient_boosting_classifier)
      values=model%decision_function(x%dense)
    type is(gradient_boosting_classifier)
      values=model%decision_function(x%dense)
    type is(frozen_estimator)
      if(model%has_method('decision_function')) then
        values=model%decision_function(x%dense)
      else
        prob=model%predict_proba(x%dense)
      end if
    class is(logistic_regression)
      values=model%decision_function(x%dense)
    type is(categorical_nb)
      prob=model%predict_proba(x%dense)
    class is(multinomial_nb)
      prob=model%predict_proba(x%dense)
    type is(gaussian_nb)
      prob=model%predict_proba(x%dense)
    type is(kneighbors_classifier)
      prob=model%predict_proba(x%dense)
    class default
      if(has_margin(model))then
        values=calibration_base_response(model,x=x%dense,calibration_method=method)
      else
        prob=calibration_base_response(model,x=x%dense,calibration_method=method)
      endif
    end select
    end if
    if(allocated(prob)) then
      if(.not.raw.and.size(labels)<=2) call require(size(prob,2)>=2, &
        'calibration probability response requires two columns')
      if(size(labels)==2.and..not.raw) then
        values=prob(:,2:2)
      else
        values=prob
      end if
    end if
    if(.not.allocated(prob).and.size(labels)==1.and..not.raw) values=-values
  end function

  recursive subroutine sigmoid_fit(map,x,y,weights)
    type(calibration_map),intent(inout)::map
    real(dp),intent(in)::x(:),y(:),weights(:)
    integer,parameter::memory=10,n=2
    real(dp)::f(size(x)),target(size(x)),point(2),gradient(2),loss,prior0,prior1,scale
    real(dp)::wa(2*memory*n+5*n+11*memory**2+8*memory),lower(2),upper(2),dsave(29)
    integer::iwa(6),nbd(2),isave(44),iterations,evaluations
    logical::lsave(4)
    character(60)::task,csave
    type(ieee_status_type)::status
    prior0=numpy_sum(pack(weights,y<=0));prior1=numpy_sum(pack(weights,y>0))
    point=[0._dp,log((prior0+1)/(prior1+1))]
    if(.not.all(ieee_is_finite(x)))then
      ! Source L-BFGS-B retains AB0 when its initial loss/gradient is NaN.
      map%a_=point(1);map%b_=point(2);return
    end if
    scale=1;if(maxval(abs(x))>=30)scale=maxval(abs(x))
    f=x/scale;target=merge((prior1+1)/(prior1+2),1/(prior0+2),y>0)
    wa=0;lower=0;upper=0;iwa=0;nbd=0;isave=0;dsave=0;lsave=.false.
    task='START';csave='';loss=0;gradient=0;iterations=0;evaluations=0
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    do
      call setulb(n,memory,point,lower,upper,nbd,loss,gradient,64._dp,1.e-6_dp,wa,iwa,task,-1, &
        csave,lsave,isave,dsave,ScipyNorm=.true.,MaxLineSearch=20,ScipyTriangular=.true.,ScipyCholesky=.true.)
      if(task(:2)=='FG')then
        call evaluate();evaluations=evaluations+1
      else if(task(:5)=='NEW_X')then
        iterations=iterations+1
        if(iterations>=15000)then
          task='STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT'
        else if(evaluations>15000)then
          task='STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT'
        end if
      else
        exit
      end if
    end do
    map%a_=point(1)/scale;map%b_=point(2)
    call ieee_set_status(status)
  contains
    subroutine evaluate()
      real(dp)::value(size(x)),g(size(x)),raw,t
      integer::i
      do i=1,size(x)
        raw=-(point(1)*f(i)+point(2))
        ! HalfBinomialLoss joint loss/gradient branches, including soft targets.
        if(raw<=-37)then
          t=exp(raw);value(i)=t-target(i)*raw;g(i)=t-target(i)
        else if(raw<=-2)then
          t=exp(raw);value(i)=calibration_log1p(t)-target(i)*raw
          g(i)=((1-target(i))*t-target(i))/(1+t)
        else if(raw<=18)then
          t=exp(-raw);value(i)=calibration_log1p(t)+(1-target(i))*raw
          g(i)=((1-target(i))-target(i)*t)/(1+t)
        else
          t=exp(-raw);value(i)=t+(1-target(i))*raw
          g(i)=((1-target(i))-target(i)*t)/(1+t)
        end if
        value(i)=value(i)*weights(i);g(i)=g(i)*weights(i)
      end do
      loss=numpy_sum(value)
      gradient=[-kernel_blas_inner_product(g,f),-numpy_sum(g)]
    end subroutine
  end subroutine

  recursive subroutine fit_maps(pair,scores,y,classes,method,weights)
    type(calibrated_pair), intent(inout) :: pair
    real(dp), intent(in) :: scores(:,:),weights(:)
    integer, intent(in) :: y(:),classes(:)
    character(*), intent(in) :: method
    real(dp) :: target(size(y))
    integer :: c,k,label,q,index
    integer,allocatable::fitted_classes(:)
    k=size(classes)
    fitted_classes=base_labels(pair%estimator_)
    q=min(size(scores,2),size(fitted_classes));if(k==2)q=min(q,1)
    allocate(pair%calibrators_(q),pair%class_indices_(q))
    do c=1,q
      index=label_index(classes,fitted_classes(c))
      call require(index>0,'calibration fitted class is absent from global classes')
      label=classes(index);pair%class_indices_(c)=index
      if(k==2)then
        ! Source label_binarize has one positive-class column. Its binary
        ! response is zipped with the first fitted class, then placed in
        ! probability column two by _CalibratedClassifier.
        call require(index==1,'Source binary calibration class index exceeds binarized target width')
        label=classes(2);pair%class_indices_(c)=2
      endif
      target=merge(1._dp,0._dp,y==label)
      if(k==1) target=0 ! Source label_binarize has an all-zero single-class column.
      pair%calibrators_(c)%isotonic_=method=='isotonic'
      if(method=='isotonic') then
        pair%calibrators_(c)%isotonic_model_%out_of_bounds='clip'
        ! Binary targets bound the exact PAV solution; contain rounding at 0/1.
        pair%calibrators_(c)%isotonic_model_%y_min=0
        pair%calibrators_(c)%isotonic_model_%y_max=1
        call pair%calibrators_(c)%isotonic_model_%fit(scores(:,c),target,weights)
      else
        call sigmoid_fit(pair%calibrators_(c),scores(:,c),target,weights)
      end if
    end do
  end subroutine

  recursive function stratified_folds(y,cv) result(folds)
    integer, intent(in) :: y(:),cv
    integer :: folds(size(y)),classes(size(y)),nclasses,i,c,offset,quota,f,j,used
    ! Encode classes by first appearance, as sklearn StratifiedKFold does.
    nclasses=0
    do i=1,size(y)
      if(any(classes(:nclasses)==y(i))) cycle
      nclasses=nclasses+1; classes(nclasses)=y(i)
    end do
    offset=0
    do c=1,nclasses
      call require(count(y==classes(c))>=cv,'calibration CV needs at least cv samples in each class')
      used=0; j=1
      do f=0,cv-1
        quota=0
        do i=offset,offset+count(y==classes(c))-1
          if(mod(i,cv)==f) quota=quota+1
        end do
        do while(quota>0)
          if(y(j)==classes(c)) then
            folds(j)=f+1; used=used+1; quota=quota-1
          end if
          j=j+1
        end do
      end do
      offset=offset+used
    end do
  end function

  recursive subroutine calibration_plan(self,y,folds)
    class(calibrated_classifier_cv),intent(inout)::self
    integer,intent(in)::y(:)
    type(index_split),allocatable,intent(out)::folds(:)
    integer,allocatable::counts(:),assignment(:),ids(:)
    integer::n,f,i
    n=size(y);ids=[(i,i=1,n)]
    if(allocated(self%cv_splits))then
      folds=self%cv_splits
      call require(size(folds)>0,'calibration CV plan is empty')
    else
      call require(self%cv>=2.and.self%cv<=n,'calibration cv must lie between two and the sample count')
      self%fold_id_=stratified_folds(y,self%cv)
      allocate(folds(self%cv))
      do f=1,self%cv
        folds(f)%train=pack(ids,self%fold_id_/=f);folds(f)%test=pack(ids,self%fold_id_==f)
      enddo
    endif
    allocate(counts(n),assignment(n));counts=0;assignment=0
    do f=1,size(folds)
      call require(allocated(folds(f)%train).and.allocated(folds(f)%test),'calibration CV indices are unallocated')
      call require(size(folds(f)%train)>0.and.size(folds(f)%test)>0,'calibration CV fold is empty')
      call require(all(folds(f)%train>=1).and.all(folds(f)%train<=n).and.all(folds(f)%test>=1).and.all(folds(f)%test<=n), &
        'calibration CV index is out of range')
      do i=1,size(folds(f)%test)
        counts(folds(f)%test(i))=counts(folds(f)%test(i))+1;assignment(folds(f)%test(i))=f
      enddo
    enddo
    if(.not.self%ensemble)call require(all(counts==1),'ensemble=False calibration requires test folds to form a partition')
    if(all(counts==1))then
      self%fold_id_=assignment
    else
      self%fold_id_=spread(0,1,n)
    endif
    self%cv_splits_=folds
  end subroutine
  recursive subroutine calibrated_fit(self,x,y,estimator,sample_weight)
    class(calibrated_classifier_cv), intent(inout) :: self
    type(feature_view),intent(in)::x
    integer, intent(in) :: y(:)
    class(*), intent(in) :: estimator
    real(dp), intent(in), optional :: sample_weight(:)
    class(*), allocatable :: model
    real(dp) :: weights(size(y))
    real(dp), allocatable :: scores(:,:),oof(:,:),aligned(:,:)
    integer :: ids(size(y)),i,n,k,q,f,pair_count,c,index
    integer, allocatable :: train(:),test(:),fitted_classes(:)
    type(index_split),allocatable::folds(:)
    logical::pairwise
    type(feature_view)::training,testing
    real(dp),allocatable,target::dense_train(:,:),dense_test(:,:)
    type(csr_matrix),target::sparse_train,sparse_test
    self%fitted_=.false.; call check_xy(x,size(y)); n=size(y)
    call require(self%method=='sigmoid'.or.self%method=='isotonic','unknown calibration method')
    select type(estimator)
    type is(svc)
    type is(nu_svc)
    type is(hist_gradient_boosting_classifier)
    type is(gradient_boosting_classifier)
    type is(frozen_estimator)
      call require(estimator%bridge_kind()==1,'calibration requires a frozen classifier')
      call require(estimator%has_method('decision_function').or.estimator%has_method('predict_proba'), &
        'frozen calibration estimator has no responses')
    class is(logistic_regression)
    type is(categorical_nb)
    class is(multinomial_nb)
    type is(gaussian_nb)
    type is(kneighbors_classifier)
    class default
      call require(calibration_base_supported(estimator),'unsupported calibrated classifier estimator')
    end select
    if(associated(x%sparse))then
      select type(estimator)
      type is(svc)
      type is(nu_svc)
      class is(logistic_regression)
      class is(multinomial_nb)
      type is(kneighbors_classifier)
      class default;call require(calibration_base_supported(estimator),'calibration base does not accept CSR features')
      end select
    end if
    pairwise=pairwise_estimator(estimator)
    if(pairwise.and..not.self%prefit)call require(x%n_rows==x%n_cols,'precomputed calibration training matrix must be square')
    weights=1
    if(present(sample_weight)) then
      call require(size(sample_weight)==n,'calibration sample weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'calibration sample weights must be finite')
      call require(all(sample_weight>=0),'calibration sample weights must be nonnegative')
      call require(maxval(sample_weight)<=huge(1._dp)/(16*real(n,dp)),'calibration weight mass exceeds working range')
      weights=sample_weight
    end if
    if(self%prefit) then
      self%classes_=base_labels(estimator)
    else
      self%classes_=unique_labels(y)
    end if
    k=size(self%classes_); call require(k>=1,'calibration requires estimator classes')
    if(.not.self%prefit.and..not.self%ensemble.and.k==1) call require(.not.has_margin(estimator), &
      'single-class calibration CV margin output is not supported by source')
    self%n_features_in_=x%n_cols; ids=[(i,i=1,n)]
    if(allocated(self%calibrated_classifiers_)) deallocate(self%calibrated_classifiers_)
    if(allocated(self%fold_id_)) deallocate(self%fold_id_)
    if(allocated(self%cv_splits_))deallocate(self%cv_splits_)
    if(self%prefit) then
      allocate(self%calibrated_classifiers_(1))
      allocate(self%calibrated_classifiers_(1)%estimator_,source=estimator)
      scores=response(estimator,x,method=self%method)
      call fit_maps(self%calibrated_classifiers_(1),scores,y,self%classes_,self%method,weights)
    else
      call calibration_plan(self,y,folds)
      pair_count=1; if(self%ensemble) pair_count=size(folds)
      allocate(self%calibrated_classifiers_(pair_count)); q=k; if(k==2) q=1
      allocate(oof(n,q))
      do f=1,size(folds)
        train=folds(f)%train;test=folds(f)%test
        ! Source cross_val_predict uses _safe_split only for ensemble=False.
        ! Its ensemble=True path takes row slices even for pairwise inputs.
        if(pairwise.and..not.self%ensemble)then
          call subset_features(x,train,dense_train,sparse_train,training,train)
          call subset_features(x,test,dense_test,sparse_test,testing,train)
        else
          call subset_features(x,train,dense_train,sparse_train,training)
          call subset_features(x,test,dense_test,sparse_test,testing)
        end if
        allocate(model,source=estimator)
        if(present(sample_weight)) then
          call fit_base(model,training,y(train),weights(train))
        else
          call fit_base(model,training,y(train))
        end if
        scores=response(model,testing,raw_cv=.not.self%ensemble,method=self%method)
        if(self%ensemble) then
          call move_alloc(model,self%calibrated_classifiers_(f)%estimator_)
          call fit_maps(self%calibrated_classifiers_(f),scores,y(test),self%classes_,self%method,weights(test))
        else
          fitted_classes=base_labels(model)
          if(has_margin(model))then
            call require(size(fitted_classes)==k,'Source calibration CV margin output requires all global classes in each training fold')
            call require(size(scores,2)>=q,'calibration response width differs from global classes')
            oof(test,:)=scores(:,1:q)
          else
            call require(size(scores,2)==size(fitted_classes),'calibration CV probability width differs from fitted classes')
            if(allocated(aligned))deallocate(aligned)
            allocate(aligned(size(test),k));aligned=0
            do c=1,min(size(fitted_classes),size(scores,2))
              index=label_index(self%classes_,fitted_classes(c));call require(index>0,'calibration CV class is absent from global classes')
              aligned(:,index)=scores(:,c)
            enddo
            if(k==2)then
              oof(test,1)=aligned(:,2)
            else
              oof(test,:)=aligned
            endif
          endif
          deallocate(model)
        end if
      end do
      if(.not.self%ensemble) then
        allocate(self%calibrated_classifiers_(1)%estimator_,source=estimator)
        call fit_base(self%calibrated_classifiers_(1)%estimator_,x,y,sample_weight)
        call fit_maps(self%calibrated_classifiers_(1),oof,y,self%classes_,self%method,weights)
      end if
    end if
    self%fitted_=.true.
  end subroutine

  recursive function map_predict(map,x) result(values)
    type(calibration_map), intent(in) :: map
    real(dp), intent(in) :: x(:)
    real(dp), allocatable :: values(:)
    real(dp) :: raw
    integer :: i
    if(map%isotonic_) then
      values=map%isotonic_model_%predict(x)
    else
      allocate(values(size(x)))
      do i=1,size(x)
        if(ieee_is_nan(x(i)))then
          values(i)=ieee_value(0._dp,ieee_quiet_nan);cycle
        end if
        if(.not.ieee_is_finite(x(i)).and.map%a_==0)then
          values(i)=ieee_value(0._dp,ieee_quiet_nan);cycle
        end if
        if(abs(map%a_)>1) then
          if(abs(x(i))>huge(1._dp)/(2*abs(map%a_))) then
            values(i)=merge(0._dp,1._dp,sign(1._dp,map%a_)==sign(1._dp,x(i))); cycle
          end if
        end if
        ! scipy.special.expit uses this expression on both signs; the
        ! algebraically equivalent negative-tail form changes probability ties.
        raw=-(map%a_*x(i)+map%b_);values(i)=1/(1+exp(-raw))
      end do
    end if
  end function

  recursive function calibrated_proba(self,x) result(prob)
    class(calibrated_classifier_cv), intent(in) :: self
    type(feature_view),intent(in)::x
    real(dp), allocatable :: prob(:,:),scores(:,:),current(:,:)
    real(dp) :: total
    integer :: f,c,i,k
    type(ieee_status_type)::status
    call require(self%fitted_,'calibrated classifier is not fitted')
    call check_x(x); call require(x%n_cols==self%n_features_in_,'calibration feature count mismatch')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    k=size(self%classes_); allocate(prob(x%n_rows,k),current(x%n_rows,k)); prob=0
    do f=1,size(self%calibrated_classifiers_)
      scores=response(self%calibrated_classifiers_(f)%estimator_,x,method=self%method); current=0
      do c=1,min(size(scores,2),size(self%calibrated_classifiers_(f)%calibrators_))
        i=self%calibrated_classifiers_(f)%class_indices_(c)
        current(:,i)=map_predict(self%calibrated_classifiers_(f)%calibrators_(c),scores(:,c))
      end do
      if(k==2) then
        current(:,1)=1-current(:,2)
      else
        do i=1,x%n_rows
          total=sum(current(i,:))
          if(total==0) then
            current(i,:)=1._dp/k
          else
            current(i,:)=current(i,:)/total
          end if
        end do
      end if
      where(current>1.and.current<=1+1.e-5_dp) current=1
      prob=prob+current
    end do
    prob=prob/size(self%calibrated_classifiers_)
    call ieee_set_status(status)
  end function

end module
