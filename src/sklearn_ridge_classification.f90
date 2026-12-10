! Ridge classification contracts: sklearn 1.6.1 linear_model/_ridge.py.
! BSD-3-Clause attribution retained in LICENSES/scikit-learn-COPYING.
module sklearn_ridge_classification
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csr_from_csc,csr_active_prefix
  use sklearn_ridge_estimator_core,only:fit_ridge_estimator
  use sklearn_ridge_solver,only:ridge_solver_options,ridge_solution
  use sklearn_sparse_classifier_cv,only:sparse_classifier_loo,dense_classifier_loo
  use,intrinsic::iso_fortran_env,only:int64
  use sklearn_common, only: dp,require,check_xy,unique_labels,label_index,dense_svd
  use sklearn_metrics, only: accuracy_score
  use sklearn_fold_splitters,only:kfold,stratified_kfold
  use sklearn_resampling,only:index_split
  use sklearn_ieee_math,only:ieee_product,ieee_total,ieee_quotient,ieee_difference
  use sklearn_named_metrics,only:known_scorer
  use sklearn_classifier_scorers,only:classifier_named_score,classifier_uses_decisions
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan
  implicit none
  private
  public :: ridge_classifier,ridge_classifier_cv
  type :: ridge_classifier
    real(dp)::tol=1.e-4_dp
    integer::max_iter=-1,random_state=0
    logical::positive=.false.,copy_x=.true.
    character(16)::solver='auto',solver_=''
    integer,allocatable::n_iter_(:)
    real(dp) :: alpha=1
    logical :: fit_intercept=.true.,class_weight_balanced=.false.
    integer :: n_features_in_=0,rank_=0,n_outputs_=1
    logical :: multilabel_=.false.
    integer, allocatable :: classes_(:)
    real(dp), allocatable :: coef_(:,:),intercept_(:)
  contains
    procedure,private::fit_vector=>ridge_class_fit,fit_matrix=>ridge_class_matrix_fit
    procedure,private::fit_sparse_vector=>ridge_class_sparse_fit,fit_sparse_matrix=>ridge_class_sparse_matrix_fit
    procedure,private::fit_csc_vector=>ridge_class_csc_fit,fit_csc_matrix=>ridge_class_csc_matrix_fit
    procedure,private::fit_scalar_vector=>ridge_class_scalar_vector,fit_scalar_matrix=>ridge_class_scalar_matrix
    procedure,private::fit_sparse_scalar_vector=>ridge_class_sparse_scalar_vector,fit_sparse_scalar_matrix=>ridge_class_sparse_scalar_matrix
    procedure,private::fit_csc_scalar_vector=>ridge_class_csc_scalar_vector,fit_csc_scalar_matrix=>ridge_class_csc_scalar_matrix
    generic::fit=>fit_vector,fit_matrix,fit_sparse_vector,fit_sparse_matrix,fit_csc_vector,fit_csc_matrix, &
      fit_scalar_vector,fit_scalar_matrix,fit_sparse_scalar_vector,fit_sparse_scalar_matrix,fit_csc_scalar_vector,fit_csc_scalar_matrix
    procedure,private::decision_dense=>ridge_class_decision,decision_sparse=>ridge_class_sparse_decision
    procedure,private::decision_csc=>ridge_class_csc_decision
    generic::decision_function=>decision_dense,decision_sparse,decision_csc
    procedure,private::predict_dense=>ridge_class_predict,predict_sparse=>ridge_class_sparse_predict
    procedure,private::predict_csc=>ridge_class_csc_predict
    generic::predict=>predict_dense,predict_sparse,predict_csc
    procedure,private::predict_matrix_dense=>ridge_class_predict_matrix,predict_matrix_sparse=>ridge_class_sparse_predict_matrix
    procedure,private::predict_matrix_csc=>ridge_class_csc_predict_matrix
    generic::predict_matrix=>predict_matrix_dense,predict_matrix_sparse,predict_matrix_csc
    procedure,private::score_vector=>ridge_class_score,score_matrix=>ridge_class_matrix_score
    procedure,private::score_sparse_vector=>ridge_class_sparse_score,score_sparse_matrix=>ridge_class_sparse_matrix_score
    procedure,private::score_csc_vector=>ridge_class_csc_score,score_csc_matrix=>ridge_class_csc_matrix_score
    generic::score=>score_vector,score_matrix,score_sparse_vector,score_sparse_matrix,score_csc_vector,score_csc_matrix
  end type
  type, extends(ridge_classifier) :: ridge_classifier_cv
    real(dp), allocatable :: alphas(:),cv_scores_(:),cv_results_(:,:,:)
    real(dp) :: alpha_=0,best_score_=0
    integer::cv=0
    character(64)::scoring='auto'
    type(index_split),allocatable::splits(:)
    logical :: store_cv_results=.false.
  contains
    procedure,private::fit_vector=>ridge_class_cv_fit,fit_matrix=>ridge_class_cv_matrix_fit
    procedure,private::fit_scalar_vector=>ridge_class_cv_scalar_vector,fit_scalar_matrix=>ridge_class_cv_scalar_matrix
    procedure,private::fit_sparse_vector=>ridge_class_cv_sparse_fit,fit_sparse_matrix=>ridge_class_cv_sparse_matrix_fit
    procedure,private::fit_sparse_scalar_vector=>ridge_class_cv_sparse_scalar_vector,fit_sparse_scalar_matrix=>ridge_class_cv_sparse_scalar_matrix
    procedure,private::fit_csc_vector=>ridge_class_cv_csc_fit,fit_csc_matrix=>ridge_class_cv_csc_matrix_fit
    procedure,private::fit_csc_scalar_vector=>ridge_class_cv_csc_scalar_vector,fit_csc_scalar_matrix=>ridge_class_cv_csc_scalar_matrix
  end type
contains
  recursive real(dp) function numpy_sum(values) result(total)
    ! NumPy 2.2.6 loops_utils.h.src pairwise reduction; retained NumPy BSD notice.
    real(dp), intent(in) :: values(:)
    real(dp) :: partial(8)
    integer :: n,i,split,whole
    n=size(values)
    if(n<8) then
      total=-0._dp
      do i=1,n
        total=total+values(i)
      end do
    else if(n<=128) then
      partial=values(:8);whole=n-mod(n,8)
      do i=9,whole,8
        partial=partial+values(i:i+7)
      end do
      total=((partial(1)+partial(2))+(partial(3)+partial(4))) &
        +((partial(5)+partial(6))+(partial(7)+partial(8)))
      do i=whole+1,n
        total=total+values(i)
      end do
    else
      split=n/2;split=split-mod(split,8)
      total=numpy_sum(values(:split))+numpy_sum(values(split+1:))
    end if
  end function
  subroutine ridge_class_setup(self,x,y,w,xmean,ymean,b,s,u,v,sample_weight,class_weight)
    class(ridge_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),allocatable,intent(out)::w(:),xmean(:),ymean(:),b(:,:),s(:),u(:,:),v(:,:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    real(dp),allocatable::targets(:,:)
    call check_xy(x,size(y))
    call ridge_class_targets(self,size(x,1),y,w,targets,sample_weight,class_weight)
    call ridge_class_decompose(self,x,targets,w,xmean,ymean,b,s,u,v)
  end subroutine
  subroutine ridge_class_targets(self,n,y,w,targets,sample_weight,class_weight)
    class(ridge_classifier),intent(inout)::self
    integer,intent(in)::n,y(:)
    real(dp),allocatable,intent(out)::w(:),targets(:,:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    real(dp),allocatable::cw(:)
    real(dp)::total
    integer,allocatable::encoded(:)
    integer::c,k,i
    call require(n>0.and.size(y)==n,'RidgeClassifier target sample count mismatch')
    self%classes_=unique_labels(y); c=size(self%classes_)
    call require(c>=1,'RidgeClassifier requires a nonempty target')
    self%multilabel_=.false.;self%n_outputs_=1
    encoded=[(label_index(self%classes_,y(i)),i=1,n)]
    w=spread(1._dp,1,n); cw=spread(1._dp,1,c)
    if(present(sample_weight)) then
      call require(size(sample_weight)==n,'RidgeClassifier sample weight count mismatch')
      call require(all(ieee_is_finite(sample_weight)),'nonfinite RidgeClassifier sample weights')
      call require(all(sample_weight>=0),'negative RidgeClassifier sample weights')
      w=sample_weight
    end if
    if(present(class_weight)) then
      call require(.not.self%class_weight_balanced,'choose balanced or explicit RidgeClassifier class weights')
      call require(size(class_weight)==c,'RidgeClassifier class weight count mismatch')
      call require(all(ieee_is_finite(class_weight)),'nonfinite RidgeClassifier class weights')
      call require(all(class_weight>=0),'negative RidgeClassifier class weights')
      cw=class_weight
    else if(self%class_weight_balanced) then
      do k=1,c
        cw(k)=real(n,dp)/(real(c,dp)*count(encoded==k))
      end do
    end if
    w=w*cw(encoded); total=sum(w)
    call require(ieee_is_finite(total),'nonfinite RidgeClassifier effective weights')
    call require(total>0,'RidgeClassifier needs positive total weight')
    k=c
    if(c<=2) k=1
    allocate(targets(n,k)); targets=-1
    do i=1,n
      if(c<=2) then
        if(c==2.and.encoded(i)==2) targets(i,1)=1
      else
        targets(i,encoded(i))=1
      end if
    end do
  end subroutine

  subroutine ridge_class_decompose(self,x,targets,w,xmean,ymean,b,s,u,v)
    class(ridge_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:),targets(:,:),w(:)
    real(dp),allocatable,intent(out)::xmean(:),ymean(:),b(:,:),s(:),u(:,:),v(:,:)
    real(dp),allocatable::a(:,:)
    real(dp)::total,cutoff
    integer::n,p,k,i
    n=size(x,1);p=size(x,2);k=size(targets,2);total=numpy_sum(w)
    xmean=spread(0._dp,1,p); ymean=spread(0._dp,1,k)
    if(self%fit_intercept) then
      xmean=matmul(w,x)/total
      if(p==1)xmean(1)=numpy_sum(w*x(:,1))/total
      if(k==1)then
        ymean(1)=numpy_sum(w*targets(:,1))/total
      else
        ! NumPy's C-order multiple-output weighted reduction runs along rows.
        ymean=0
        do i=1,n
          ymean=ymean+w(i)*targets(i,:)
        end do
        ymean=ymean/total
      end if
    end if
    a=(x-spread(xmean,1,n))*spread(sqrt(w),2,p)
    b=(targets-spread(ymean,1,n))*spread(sqrt(w),2,k)
    allocate(s(p),u(n,p),v(p,p)); call dense_svd(a,s,u,v)
    cutoff=epsilon(1._dp)*max(n,p)*maxval(s)
    self%rank_=count(s>cutoff); self%n_features_in_=p
    ! Match dense_svd's rank truncation in both coefficient and LOO calculations.
    do i=1,p
      if(s(i)<=cutoff) then
        s(i)=0; u(:,i)=0
      end if
    end do
  end subroutine

  subroutine ridge_class_coefficients(self,alpha,s,u,v,b,xmean,ymean)
    class(ridge_classifier), intent(inout) :: self
    real(dp), intent(in) :: alpha,s(:),u(:,:),v(:,:),b(:,:),xmean(:),ymean(:)
    real(dp), allocatable :: projection(:,:)
    integer :: j
    projection=matmul(transpose(u),b)
    do j=1,size(s)
      if(s(j)>0) then
        projection(j,:)=projection(j,:)*(s(j)/(s(j)**2+alpha))
      else
        projection(j,:)=0
      end if
    end do
    self%coef_=transpose(matmul(v,projection))
    self%intercept_=ymean-matmul(self%coef_,xmean)
  end subroutine

  subroutine ridge_class_fit(self,x,y,sample_weight,class_weight)
    class(ridge_classifier), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), intent(in), optional :: sample_weight(:),class_weight(:)
    real(dp), allocatable :: w(:),targets(:,:)
    call require(ieee_is_finite(self%alpha),'nonfinite RidgeClassifier alpha')
    call require(self%alpha>=0,'RidgeClassifier alpha must be nonnegative')
    call check_xy(x,size(y))
    call ridge_class_targets(self,size(x,1),y,w,targets,sample_weight,class_weight)
    call ridge_class_dense_refit(self,x,targets,w)
  end subroutine

  subroutine ridge_class_cv_fit(self,x,y,sample_weight,class_weight)
    class(ridge_classifier_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    call ridge_class_cv_core(self,x,sample_weight,vector_y=y,vector_class_weight=class_weight)
  end subroutine
  subroutine ridge_class_cv_matrix_fit(self,x,y,sample_weight,class_weight)
    class(ridge_classifier_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    call ridge_class_cv_core(self,x,sample_weight,matrix_y=y,matrix_class_weight=class_weight)
  end subroutine
  subroutine ridge_class_cv_scalar_vector(self,x,y,sample_weight,class_weight)
    class(ridge_classifier_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:),sample_weight
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::class_weight(:)
    call ridge_class_cv_fit(self,x,y,spread(sample_weight,1,size(x,1)),class_weight)
  end subroutine
  subroutine ridge_class_cv_scalar_matrix(self,x,y,sample_weight,class_weight)
    class(ridge_classifier_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:),sample_weight
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::class_weight(:)
    call ridge_class_cv_matrix_fit(self,x,y,spread(sample_weight,1,size(x,1)),class_weight)
  end subroutine

  subroutine ridge_class_cv_core(self,x,sample_weight,vector_y,matrix_y,vector_class_weight,matrix_class_weight)
    class(ridge_classifier_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::sample_weight(:),vector_class_weight(:),matrix_class_weight(:)
    integer,optional,intent(in)::vector_y(:),matrix_y(:,:)
    real(dp), allocatable :: w(:),xm(:),ym(:),b(:,:),s(:),u(:,:),v(:,:),projection(:,:),outside(:,:),targets(:,:)
    real(dp), allocatable :: remainder(:),inverse(:),dual(:,:),diagonal(:),errors(:,:),predictions(:,:),raw_targets(:,:)
    integer,allocatable::truth(:,:),guessed(:,:),identity_classes(:)
    real(dp) :: alpha,score,total
    integer :: n,p,k,j,i,best,positive,c
    logical::valid_score
    logical :: full_span
    call ridge_class_cv_controls(self)
    call require(self%scoring=='auto'.or.known_scorer(self%scoring),'unknown RidgeClassifierCV scorer')
    if(.not.allocated(self%alphas)) self%alphas=[.1_dp,1._dp,10._dp]
    call require(size(self%alphas)>0,'RidgeClassifierCV needs candidate alphas')
    call require(all(ieee_is_finite(self%alphas)),'nonfinite RidgeClassifierCV alphas')
    if(self%cv==0.and..not.allocated(self%splits))then
      call require(all(self%alphas>0),'RidgeClassifierCV LOO alphas must be positive')
    else
      call require(all(self%alphas>=0),'RidgeClassifierCV alphas must be nonnegative')
      call require(.not.self%store_cv_results,'cv!=None and store_cv_results=True are incompatible')
    endif
    if(self%cv/=0.or.allocated(self%splits))then
      if(present(matrix_y))then
        call check_xy(x,size(matrix_y,1))
        call ridge_class_matrix_targets(self,size(x,1),matrix_y,w,targets,sample_weight,matrix_class_weight)
      else
        call check_xy(x,size(vector_y))
        call ridge_class_targets(self,size(x,1),vector_y,w,targets,sample_weight,vector_class_weight)
      endif
      call ridge_class_explicit_cv(self,x,w,targets,vector_y,matrix_y)
      return
    endif
    if(self%cv==0.and..not.allocated(self%splits).and.size(x,1)<=size(x,2))then
      if(present(matrix_y))then
        call check_xy(x,size(matrix_y,1))
        call ridge_class_matrix_targets(self,size(x,1),matrix_y,w,targets,sample_weight,matrix_class_weight)
      else
        call check_xy(x,size(vector_y))
        call ridge_class_targets(self,size(x,1),vector_y,w,targets,sample_weight,vector_class_weight)
      endif
      if(self%store_cv_results)then
        call dense_classifier_loo(x,targets,w,self%alphas,self%fit_intercept,self%scoring,self%coef_,self%intercept_, &
          self%alpha_,self%best_score_,self%cv_scores_,self%cv_results_)
      else
        call dense_classifier_loo(x,targets,w,self%alphas,self%fit_intercept,self%scoring,self%coef_,self%intercept_, &
          self%alpha_,self%best_score_,self%cv_scores_)
      endif
      self%alpha=self%alpha_;self%n_features_in_=size(x,2);self%rank_=0
      return
    endif
    if(present(matrix_y))then
      call ridge_class_setup_matrix(self,x,matrix_y,w,xm,ym,b,s,u,v,sample_weight,matrix_class_weight)
    else
      call ridge_class_setup(self,x,vector_y,w,xm,ym,b,s,u,v,sample_weight,vector_class_weight)
    end if
    n=size(x,1); p=size(x,2); k=size(b,2); positive=count(w>0)
    call require(positive>=2,'RidgeClassifierCV needs at least two positive-weight samples')
    total=sum(w); projection=matmul(transpose(u),b)
    outside=b-matmul(u,projection); remainder=1-sum(u*u,dim=2)
    if(self%fit_intercept) remainder=remainder-w/total
    full_span=self%rank_==positive-merge(1,0,self%fit_intercept)
    if(full_span) then
      ! Avoid cancellation of tiny alpha terms for interpolating wide designs.
      outside=0; where(w>0) remainder=0
    end if
    remainder=max(0._dp,remainder)
    allocate(inverse(p),dual(n,k),diagonal(n),errors(n,k))
    self%cv_scores_=spread(0._dp,1,size(self%alphas))
    if(self%store_cv_results)then
      if(allocated(self%cv_results_))deallocate(self%cv_results_)
      allocate(self%cv_results_(n,k,size(self%alphas)))
    endif
    if(self%scoring/='auto')then
      allocate(truth(n,1),guessed(n,1),predictions(n,k));identity_classes=[(i-1,i=1,k)]
      if(self%multilabel_)then
        raw_targets=real(matrix_y,dp);where(matrix_y==0)raw_targets=-1
        truth(:,1)=argmax_rows(raw_targets)-1
      else if(k==1)then
        truth=0
      else
        do i=1,n
          if(present(vector_y))then
            truth(i,1)=label_index(self%classes_,vector_y(i))-1
          else
            truth(i,1)=label_index(self%classes_,matrix_y(i,1))-1
          endif
        enddo
      endif
    endif
    best=1
    do j=1,size(self%alphas)
      alpha=self%alphas(j); inverse=0
      do i=1,p
        if(s(i)>0) inverse(i)=1/(s(i)**2+alpha)
      end do
      dual=outside/alpha+matmul(u,projection*spread(inverse,2,k))
      diagonal=remainder/alpha+matmul(u*u,inverse)
      errors=0
      do i=1,n
        if(w(i)==0) cycle
        call require(diagonal(i)>0,'RidgeClassifierCV singular LOO denominator')
        errors(i,:)=(dual(i,:)/diagonal(i))**2
      end do
      if(self%scoring=='auto')then
        score=-sum(errors)/real(n*k,dp)
        if(self%store_cv_results)self%cv_results_(:,:,j)=errors
      else
        do c=1,k
          do i=1,n
            predictions(i,c)=ieee_difference(b(i,c),ieee_quotient(dual(i,c),diagonal(i)))
            predictions(i,c)=ieee_quotient(predictions(i,c),sqrt(w(i)))
            predictions(i,c)=ieee_difference(predictions(i,c),-ym(c))
          enddo
        enddo
        guessed(:,1)=argmax_rows(predictions)-1
        score=classifier_named_score(self%scoring,truth,guessed,predictions,identity_classes,valid_score,w,identity=.true.)
        call require(valid_score,'RidgeClassifierCV scorer failed for LOO responses')
        if(self%store_cv_results)self%cv_results_(:,:,j)=predictions
      endif
      self%cv_scores_(j)=score
      if(j>1)then
        if(.not.ieee_is_nan(score).and..not.ieee_is_nan(self%cv_scores_(best)))then
          if(score>self%cv_scores_(best))best=j
        endif
      endif
    end do
    self%alpha_=self%alphas(best); self%best_score_=self%cv_scores_(best); self%alpha=self%alpha_
    call ridge_class_coefficients(self,self%alpha_,s,u,v,b,xm,ym)
  end subroutine

  subroutine ridge_class_explicit_cv(self,x,w,targets,vector_y,matrix_y)
    class(ridge_classifier_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:),w(:),targets(:,:)
    integer,optional,intent(in)::vector_y(:),matrix_y(:,:)
    type(index_split),allocatable::folds(:)
    type(kfold)::plain
    type(stratified_kfold)::stratified
    type(ridge_classifier)::model
    real(dp),allocatable::decision(:,:)
    real(dp)::score,fold_score
    integer,allocatable::fold_true(:,:),fold_prediction(:,:)
    logical::possible,zero_mass,valid_score
    integer::i,j,best,n
    n=size(x,1)
    if(allocated(self%splits))then
      call require(size(self%splits)>0,'RidgeClassifierCV needs at least one split')
      folds=self%splits
      do j=1,size(folds)
        call require(allocated(folds(j)%train).and.allocated(folds(j)%test),'RidgeClassifierCV split indices must be allocated')
        call require(all(folds(j)%train>=1).and.all(folds(j)%train<=n),'RidgeClassifierCV train index out of bounds')
        call require(all(folds(j)%test>=1).and.all(folds(j)%test<=n),'RidgeClassifierCV test index out of bounds')
      enddo
    else
      call require(self%cv>=2,'RidgeClassifierCV cv must be zero (LOO) or at least two')
      if(present(vector_y))then
        stratified%n_splits=self%cv;folds=stratified%split(vector_y)
      else if(size(matrix_y,2)==1)then
        stratified%n_splits=self%cv;folds=stratified%split(matrix_y(:,1))
      else
        plain%n_splits=self%cv;folds=plain%split(n)
      endif
    endif
    possible=.false.
    do j=1,size(folds)
      if(size(folds(j)%train)==0)cycle
      if(self%fit_intercept.and.all(w(folds(j)%train)==0))cycle
      possible=.true.
    enddo
    call require(possible,'all RidgeClassifierCV training folds failed')
    self%cv_scores_=spread(0._dp,1,size(self%alphas));best=1
    model%fit_intercept=self%fit_intercept
    do i=1,size(self%alphas)
      model%alpha=self%alphas(i);score=0
      do j=1,size(folds)
        if(size(folds(j)%train)==0.or.size(folds(j)%test)==0)then
          score=ieee_value(0._dp,ieee_quiet_nan);cycle
        endif
        zero_mass=all(w(folds(j)%train)==0)
        if(zero_mass.and.self%fit_intercept)then
          score=ieee_value(0._dp,ieee_quiet_nan);cycle
        endif
        ! Effective class/sample weights are computed on the full target once,
        ! exactly as RidgeClassifierCV._prepare_data before GridSearchCV.
        if(present(vector_y))then
          if(zero_mass)then
            call model%fit(x(folds(j)%train,:),vector_y(folds(j)%train))
          else
            call model%fit(x(folds(j)%train,:),vector_y(folds(j)%train),w(folds(j)%train))
          endif
        else
          if(zero_mass)then
            call model%fit(x(folds(j)%train,:),matrix_y(folds(j)%train,:))
          else
            call model%fit(x(folds(j)%train,:),matrix_y(folds(j)%train,:),w(folds(j)%train))
          endif
        endif
        if(zero_mass)then
          model%coef_=0;model%intercept_=0
        endif
        if(.not.classifier_uses_decisions(self%scoring).and..not.model%multilabel_.and.size(model%classes_)==1)then
          decision=model%decision_function(x(folds(j)%test,:))
          if(any(decision(:,1)>0))then
            score=ieee_value(0._dp,ieee_quiet_nan);cycle
          endif
        endif
        ! Source explicit-CV validation is unweighted, even for weighted fits.
        if(self%scoring=='auto')then
          if(present(vector_y))then
            score=score+model%score(x(folds(j)%test,:),vector_y(folds(j)%test))
          else
            score=score+model%score(x(folds(j)%test,:),matrix_y(folds(j)%test,:))
          endif
        else
          if(present(vector_y))then
            fold_true=reshape(vector_y(folds(j)%test),[size(folds(j)%test),1])
          else
            fold_true=matrix_y(folds(j)%test,:)
          endif
          if(classifier_uses_decisions(self%scoring))then
            fold_prediction=spread(spread(0,1,size(folds(j)%test)),2,size(fold_true,2))
          else
            fold_prediction=model%predict_matrix(x(folds(j)%test,:))
          endif
          decision=model%decision_function(x(folds(j)%test,:))
          fold_score=classifier_named_score(self%scoring,fold_true,fold_prediction,decision,model%classes_,valid_score)
          if(valid_score)then
            score=score+fold_score
          else
            score=ieee_value(0._dp,ieee_quiet_nan)
          endif
        endif
      enddo
      self%cv_scores_(i)=score/size(folds)
      if(i>1)then
        if(ieee_is_nan(self%cv_scores_(i)))cycle
        if(ieee_is_nan(self%cv_scores_(best)))then
          best=i
        else if(self%cv_scores_(i)>self%cv_scores_(best))then
          best=i
        endif
      endif
    enddo
    self%alpha_=self%alphas(best);self%best_score_=self%cv_scores_(best);self%alpha=self%alpha_
    call ridge_class_dense_refit(self,x,targets,w)
  end subroutine

  function argmax_rows(values)result(indices)
    real(dp),intent(in)::values(:,:)
    integer::indices(size(values,1)),i,j,best
    do i=1,size(values,1)
      best=1
      if(.not.ieee_is_nan(values(i,best)))then
        do j=2,size(values,2)
          if(ieee_is_nan(values(i,j)))then
            best=j;exit
          endif
          if(values(i,j)>values(i,best))best=j
        enddo
      endif
      indices(i)=best
    enddo
  end function

  function ridge_class_decision(self,x) result(scores)
    class(ridge_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: scores(:,:)
    call require(allocated(self%coef_),'RidgeClassifier is not fitted')
    call check_xy(transpose(x),self%n_features_in_)
    scores=matmul(x,transpose(self%coef_))+spread(self%intercept_,1,size(x,1))
  end function

  function ridge_class_predict(self,x) result(labels)
    class(ridge_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: labels(:)
    real(dp), allocatable :: scores(:,:)
    call require(.not.self%multilabel_,'multilabel RidgeClassifier requires predict_matrix')
    scores=self%decision_function(x)
    if(size(self%classes_)==1)then
      call require(all(scores(:,1)<=0),'single-class RidgeClassifier prediction index exceeds fitted classes')
      labels=spread(self%classes_(1),1,size(x,1))
    else if(size(self%classes_)==2) then
      labels=self%classes_(merge(2,1,scores(:,1)>0))
    else
      labels=self%classes_(maxloc(scores,dim=2))
    end if
  end function

  real(dp) function ridge_class_score(self,x,y,sample_weight) result(score)
    class(ridge_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    score=accuracy_score(y,self%predict(x),sample_weight=sample_weight)
  end function

  subroutine ridge_class_setup_matrix(self,x,y,w,xmean,ymean,b,s,u,v,sample_weight,class_weight)
    class(ridge_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),allocatable,intent(out)::w(:),xmean(:),ymean(:),b(:,:),s(:),u(:,:),v(:,:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    real(dp),allocatable::targets(:,:)
    call check_xy(x,size(y,1))
    call ridge_class_matrix_targets(self,size(x,1),y,w,targets,sample_weight,class_weight)
    call ridge_class_decompose(self,x,targets,w,xmean,ymean,b,s,u,v)
  end subroutine
  subroutine ridge_class_matrix_targets(self,n,y,w,targets,sample_weight,class_weight)
    class(ridge_classifier),intent(inout)::self
    integer,intent(in)::n,y(:,:)
    real(dp),allocatable,intent(out)::w(:),targets(:,:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    real(dp),allocatable::local_weight(:),class_product(:)
    real(dp)::total_weight
    integer,allocatable::all_classes(:),local_classes(:)
    integer::q,j,i,c
    call require(n>0.and.size(y,1)==n,'RidgeClassifier target sample count mismatch')
    call require(size(y,2)>0,'RidgeClassifier target has no outputs')
    if(size(y,2)==1)then
      call ridge_class_targets(self,n,y(:,1),w,targets,sample_weight,class_weight)
      return
    endif
    q=size(y,2)
    all_classes=unique_labels(reshape(y,[size(y)]))
    call require(size(all_classes)<=2,'RidgeClassifier requires multilabel indicators for multiple outputs')
    self%multilabel_=.true.;self%n_outputs_=q;self%classes_=[(j-1,j=1,q)]
    w=spread(1._dp,1,n)
    if(present(sample_weight))then
      call require(size(sample_weight)==n,'RidgeClassifier sample weight count mismatch')
      call require(all(ieee_is_finite(sample_weight)),'nonfinite RidgeClassifier sample weights')
      call require(all(sample_weight>=0),'negative RidgeClassifier sample weights')
      w=sample_weight
    end if
    call require(.not.present(class_weight),'Source RidgeClassifier does not bind explicit class weights for multilabel targets')
    class_product=spread(1._dp,1,n)
    do j=1,q
      if(self%class_weight_balanced)then
        local_classes=unique_labels(y(:,j));c=size(local_classes)
        local_weight=[(real(n,dp)/(real(c,dp)*count(y(:,j)==local_classes(i))),i=1,c)]
        do i=1,n
          class_product(i)=ieee_product(class_product(i),local_weight(label_index(local_classes,y(i,j))))
        end do
      end if
    end do
    w=[(ieee_product(w(i),class_product(i)),i=1,n)]
    call require(all(ieee_is_finite(w)),'nonfinite RidgeClassifier effective weights')
    total_weight=ieee_total(w)
    call require(ieee_is_finite(total_weight),'nonfinite RidgeClassifier total weight')
    call require(total_weight>0,'RidgeClassifier needs positive total weight')
    ! LabelBinarizer(pos_label=1,neg_label=-1) preserves nonzero indicator
    ! values when pos_label is 1, including noncanonical two-label inputs.
    targets=real(y,dp);where(y==0)targets=-1
  end subroutine

  subroutine ridge_class_matrix_fit(self,x,y,sample_weight,class_weight)
    class(ridge_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    real(dp),allocatable::w(:),targets(:,:)
    call require(ieee_is_finite(self%alpha),'nonfinite RidgeClassifier alpha')
    call require(self%alpha>=0,'RidgeClassifier alpha must be nonnegative')
    call check_xy(x,size(y,1))
    call ridge_class_matrix_targets(self,size(x,1),y,w,targets,sample_weight,class_weight)
    call ridge_class_dense_refit(self,x,targets,w)
  end subroutine
  function ridge_class_predict_matrix(self,x)result(labels)
    class(ridge_classifier),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer,allocatable::labels(:,:)
    if(self%multilabel_)then
      labels=merge(1,0,self%decision_function(x)>0)
    else
      labels=reshape(self%predict(x),[size(x,1),1])
    end if
  end function
  real(dp) function ridge_class_matrix_score(self,x,y,sample_weight)result(score)
    class(ridge_classifier),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    score=accuracy_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function

  subroutine ridge_class_sparse_refit(self,x,targets,w)
    class(ridge_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::targets(:,:),w(:)
    type(ridge_solver_options)::options
    type(ridge_solution)::fit
    options=ridge_class_solver_options(self)
    fit=fit_ridge_estimator(x,targets,[self%alpha],options,self%fit_intercept,w)
    self%solver_=fit%solver;self%n_iter_=fit%n_iter
    self%coef_=fit%coefficients;self%intercept_=fit%intercept
    self%n_features_in_=x%n_cols;self%rank_=0
  end subroutine
  subroutine ridge_class_sparse_fit_core(self,x,y,sample_weight,class_weight)
    class(ridge_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    real(dp),allocatable::w(:),targets(:,:)
    call x%validate()
    call require(x%n_cols>0.and.all(ieee_is_finite(x%data)),'invalid RidgeClassifier sparse features')
    call require(ieee_is_finite(self%alpha),'nonfinite RidgeClassifier alpha')
    call require(self%alpha>=0,'RidgeClassifier alpha must be nonnegative')
    call ridge_class_targets(self,x%n_rows,y,w,targets,sample_weight,class_weight)
    call ridge_class_sparse_refit(self,x,targets,w)
  end subroutine
  subroutine ridge_class_sparse_matrix_fit_core(self,x,y,sample_weight,class_weight)
    class(ridge_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    real(dp),allocatable::w(:),targets(:,:)
    call x%validate()
    call require(x%n_cols>0.and.all(ieee_is_finite(x%data)),'invalid RidgeClassifier sparse features')
    call require(ieee_is_finite(self%alpha),'nonfinite RidgeClassifier alpha')
    call require(self%alpha>=0,'RidgeClassifier alpha must be nonnegative')
    call ridge_class_matrix_targets(self,x%n_rows,y,w,targets,sample_weight,class_weight)
    call ridge_class_sparse_refit(self,x,targets,w)
  end subroutine
  subroutine ridge_class_cv_sparse_fit(self,x,y,sample_weight,class_weight)
    class(ridge_classifier_cv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    call ridge_class_cv_sparse_core(self,csr_active_prefix(x),sample_weight,vector_y=y,vector_class_weight=class_weight)
  end subroutine
  subroutine ridge_class_cv_sparse_matrix_fit(self,x,y,sample_weight,class_weight)
    class(ridge_classifier_cv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    call ridge_class_cv_sparse_core(self,csr_active_prefix(x),sample_weight,matrix_y=y,matrix_class_weight=class_weight)
  end subroutine
  subroutine ridge_class_cv_sparse_scalar_vector(self,x,y,sample_weight,class_weight)
    class(ridge_classifier_cv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),intent(in)::sample_weight
    real(dp),optional,intent(in)::class_weight(:)
    call ridge_class_cv_sparse_fit(self,x,y,spread(sample_weight,1,x%n_rows),class_weight)
  end subroutine
  subroutine ridge_class_cv_sparse_scalar_matrix(self,x,y,sample_weight,class_weight)
    class(ridge_classifier_cv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),intent(in)::sample_weight
    real(dp),optional,intent(in)::class_weight(:)
    call ridge_class_cv_sparse_matrix_fit(self,x,y,spread(sample_weight,1,x%n_rows),class_weight)
  end subroutine
  subroutine ridge_class_cv_sparse_core(self,x,sample_weight,vector_y,matrix_y,vector_class_weight,matrix_class_weight)
    class(ridge_classifier_cv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:),vector_class_weight(:),matrix_class_weight(:)
    integer,optional,intent(in)::vector_y(:),matrix_y(:,:)
    real(dp),allocatable::w(:),targets(:,:)
    call x%validate()
    call require(x%n_cols>0.and.all(ieee_is_finite(x%data)),'invalid RidgeClassifierCV sparse features')
    call ridge_class_cv_controls(self)
    call require(self%scoring=='auto'.or.known_scorer(self%scoring),'unknown RidgeClassifierCV scorer')
    if(.not.allocated(self%alphas))self%alphas=[.1_dp,1._dp,10._dp]
    call require(size(self%alphas)>0,'RidgeClassifierCV needs candidate alphas')
    call require(all(ieee_is_finite(self%alphas)),'nonfinite RidgeClassifierCV alphas')
    if(self%cv==0.and..not.allocated(self%splits))then
      call require(all(self%alphas>0),'RidgeClassifierCV LOO alphas must be positive')
    else
      call require(all(self%alphas>=0),'RidgeClassifierCV alphas must be nonnegative')
      call require(.not.self%store_cv_results,'cv!=None and store_cv_results=True are incompatible')
    endif
    if(present(vector_y))then
      call ridge_class_targets(self,x%n_rows,vector_y,w,targets,sample_weight,vector_class_weight)
    else
      call ridge_class_matrix_targets(self,x%n_rows,matrix_y,w,targets,sample_weight,matrix_class_weight)
    endif
    if(self%cv/=0.or.allocated(self%splits))then
      call ridge_class_sparse_explicit_cv(self,x,w,targets,vector_y,matrix_y)
    else
      if(self%store_cv_results)then
        call sparse_classifier_loo(x,targets,w,self%alphas,self%fit_intercept,self%scoring,self%coef_,self%intercept_, &
          self%alpha_,self%best_score_,self%cv_scores_,self%cv_results_)
      else
        call sparse_classifier_loo(x,targets,w,self%alphas,self%fit_intercept,self%scoring,self%coef_,self%intercept_, &
          self%alpha_,self%best_score_,self%cv_scores_)
      endif
      self%alpha=self%alpha_
    endif
    self%n_features_in_=x%n_cols;self%rank_=0
  end subroutine
  function ridge_class_sparse_decision(self,x)result(scores)
    class(ridge_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::scores(:,:)
    type(csr_matrix)::active
    call require(allocated(self%coef_),'RidgeClassifier is not fitted')
    active=csr_active_prefix(x)
    call require(active%n_cols==self%n_features_in_.and.all(ieee_is_finite(active%data)),'invalid RidgeClassifier sparse query')
    scores=active%matmul(transpose(self%coef_))+spread(self%intercept_,1,x%n_rows)
  end function
  function ridge_class_sparse_predict(self,x)result(labels)
    class(ridge_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::labels(:)
    real(dp),allocatable::scores(:,:)
    call require(.not.self%multilabel_,'multilabel RidgeClassifier requires predict_matrix')
    scores=self%decision_function(x)
    if(size(self%classes_)==1)then
      call require(all(scores(:,1)<=0),'single-class RidgeClassifier prediction index exceeds fitted classes')
      labels=spread(self%classes_(1),1,x%n_rows)
    else if(size(self%classes_)==2)then
      labels=self%classes_(merge(2,1,scores(:,1)>0))
    else
      labels=self%classes_(maxloc(scores,dim=2))
    endif
  end function
  function ridge_class_sparse_predict_matrix(self,x)result(labels)
    class(ridge_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::labels(:,:)
    if(self%multilabel_)then
      labels=merge(1,0,self%decision_function(x)>0)
    else
      labels=reshape(self%predict(x),[x%n_rows,1])
    endif
  end function
  real(dp)function ridge_class_sparse_score(self,x,y,sample_weight)result(score)
    class(ridge_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    score=accuracy_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  real(dp)function ridge_class_sparse_matrix_score(self,x,y,sample_weight)result(score)
    class(ridge_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    score=accuracy_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  function ridge_class_rows(x,rows)result(subset)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::rows(:)
    type(csr_matrix)::subset
    integer(int64)::total
    integer::i,k,first,last
    call require(all(rows>=1).and.all(rows<=x%n_rows),'RidgeClassifierCV CSR row index out of range')
    call require(size(rows,kind=int64)<int(huge(1),int64),'RidgeClassifierCV CSR row count exceeds integer capacity')
    subset%n_rows=size(rows);subset%n_cols=x%n_cols
    allocate(subset%indptr(size(rows)+1));subset%indptr(1)=1;total=0
    do i=1,size(rows)
      total=total+int(x%indptr(rows(i)+1),int64)-x%indptr(rows(i))
      call require(total<int(huge(1),int64),'RidgeClassifierCV CSR fold exceeds integer capacity')
      subset%indptr(i+1)=int(total)+1
    enddo
    allocate(subset%indices(int(total)),subset%data(int(total)));k=1
    do i=1,size(rows)
      first=x%indptr(rows(i));last=x%indptr(rows(i)+1)-1
      subset%indices(k:k+last-first)=x%indices(first:last);subset%data(k:k+last-first)=x%data(first:last)
      k=k+last-first+1
    enddo
  end function
  subroutine ridge_class_sparse_explicit_cv(self,x,w,targets,vector_y,matrix_y)
    class(ridge_classifier_cv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::w(:),targets(:,:)
    integer,optional,intent(in)::vector_y(:),matrix_y(:,:)
    type(index_split),allocatable::folds(:)
    type(kfold)::plain
    type(stratified_kfold)::stratified
    type(ridge_classifier)::model
    real(dp),allocatable::decision(:,:)
    real(dp)::score,fold_score
    integer,allocatable::fold_true(:,:),fold_prediction(:,:)
    logical::possible,zero_mass,valid_score
    integer::i,j,best,n
    n=x%n_rows
    if(allocated(self%splits))then
      call require(size(self%splits)>0,'RidgeClassifierCV needs at least one split')
      folds=self%splits
      do j=1,size(folds)
        call require(allocated(folds(j)%train).and.allocated(folds(j)%test),'RidgeClassifierCV split indices must be allocated')
        call require(all(folds(j)%train>=1).and.all(folds(j)%train<=n),'RidgeClassifierCV train index out of bounds')
        call require(all(folds(j)%test>=1).and.all(folds(j)%test<=n),'RidgeClassifierCV test index out of bounds')
      enddo
    else
      call require(self%cv>=2,'RidgeClassifierCV cv must be zero (LOO) or at least two')
      if(present(vector_y))then
        stratified%n_splits=self%cv;folds=stratified%split(vector_y)
      else if(size(matrix_y,2)==1)then
        stratified%n_splits=self%cv;folds=stratified%split(matrix_y(:,1))
      else
        plain%n_splits=self%cv;folds=plain%split(n)
      endif
    endif
    possible=.false.
    do j=1,size(folds)
      if(size(folds(j)%train)==0)cycle
      if(self%fit_intercept.and.all(w(folds(j)%train)==0))cycle
      possible=.true.
    enddo
    call require(possible,'all RidgeClassifierCV training folds failed')
    self%cv_scores_=spread(0._dp,1,size(self%alphas));best=1
    model%fit_intercept=self%fit_intercept
    do i=1,size(self%alphas)
      model%alpha=self%alphas(i);score=0
      do j=1,size(folds)
        if(size(folds(j)%train)==0.or.size(folds(j)%test)==0)then
          score=ieee_value(0._dp,ieee_quiet_nan);cycle
        endif
        zero_mass=all(w(folds(j)%train)==0)
        if(zero_mass.and.self%fit_intercept)then
          score=ieee_value(0._dp,ieee_quiet_nan);cycle
        endif
        ! Effective class/sample weights are computed on the full target once,
        ! exactly as RidgeClassifierCV._prepare_data before GridSearchCV.
        if(present(vector_y))then
          if(zero_mass)then
            call model%fit(ridge_class_rows(x,folds(j)%train),vector_y(folds(j)%train))
          else
            call model%fit(ridge_class_rows(x,folds(j)%train),vector_y(folds(j)%train),w(folds(j)%train))
          endif
        else
          if(zero_mass)then
            call model%fit(ridge_class_rows(x,folds(j)%train),matrix_y(folds(j)%train,:))
          else
            call model%fit(ridge_class_rows(x,folds(j)%train),matrix_y(folds(j)%train,:),w(folds(j)%train))
          endif
        endif
        if(zero_mass)then
          model%coef_=0;model%intercept_=0
        endif
        if(.not.classifier_uses_decisions(self%scoring).and..not.model%multilabel_.and.size(model%classes_)==1)then
          decision=model%decision_function(ridge_class_rows(x,folds(j)%test))
          if(any(decision(:,1)>0))then
            score=ieee_value(0._dp,ieee_quiet_nan);cycle
          endif
        endif
        ! Source explicit-CV validation is unweighted, even for weighted fits.
        if(self%scoring=='auto')then
          if(present(vector_y))then
            score=score+model%score(ridge_class_rows(x,folds(j)%test),vector_y(folds(j)%test))
          else
            score=score+model%score(ridge_class_rows(x,folds(j)%test),matrix_y(folds(j)%test,:))
          endif
        else
          if(present(vector_y))then
            fold_true=reshape(vector_y(folds(j)%test),[size(folds(j)%test),1])
          else
            fold_true=matrix_y(folds(j)%test,:)
          endif
          if(classifier_uses_decisions(self%scoring))then
            fold_prediction=spread(spread(0,1,size(folds(j)%test)),2,size(fold_true,2))
          else
            fold_prediction=model%predict_matrix(ridge_class_rows(x,folds(j)%test))
          endif
          decision=model%decision_function(ridge_class_rows(x,folds(j)%test))
          fold_score=classifier_named_score(self%scoring,fold_true,fold_prediction,decision,model%classes_,valid_score)
          if(valid_score)then
            score=score+fold_score
          else
            score=ieee_value(0._dp,ieee_quiet_nan)
          endif
        endif
      enddo
      self%cv_scores_(i)=score/size(folds)
      if(i>1)then
        if(ieee_is_nan(self%cv_scores_(i)))cycle
        if(ieee_is_nan(self%cv_scores_(best)))then
          best=i
        else if(self%cv_scores_(i)>self%cv_scores_(best))then
          best=i
        endif
      endif
    enddo
    self%alpha_=self%alphas(best);self%best_score_=self%cv_scores_(best);self%alpha=self%alpha_
    call ridge_class_sparse_refit(self,x,targets,w)
  end subroutine
  subroutine ridge_class_sparse_fit(self,x,y,sample_weight,class_weight)
    class(ridge_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    call ridge_class_sparse_fit_core(self,csr_active_prefix(x),y,sample_weight,class_weight)
  end subroutine
  subroutine ridge_class_sparse_matrix_fit(self,x,y,sample_weight,class_weight)
    class(ridge_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    call ridge_class_sparse_matrix_fit_core(self,csr_active_prefix(x),y,sample_weight,class_weight)
  end subroutine
  subroutine ridge_class_csc_fit(self,x,y,sample_weight,class_weight)
    class(ridge_classifier),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    call ridge_class_sparse_fit(self,csr_from_csc(x),y,sample_weight,class_weight)
  end subroutine
  subroutine ridge_class_csc_matrix_fit(self,x,y,sample_weight,class_weight)
    class(ridge_classifier),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    call ridge_class_sparse_matrix_fit(self,csr_from_csc(x),y,sample_weight,class_weight)
  end subroutine
  subroutine ridge_class_cv_csc_fit(self,x,y,sample_weight,class_weight)
    class(ridge_classifier_cv),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    call ridge_class_cv_sparse_fit(self,csr_from_csc(x),y,sample_weight,class_weight)
  end subroutine
  subroutine ridge_class_cv_csc_scalar_vector(self,x,y,sample_weight,class_weight)
    class(ridge_classifier_cv),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),intent(in)::sample_weight
    real(dp),optional,intent(in)::class_weight(:)
    call ridge_class_cv_csc_fit(self,x,y,spread(sample_weight,1,x%n_rows),class_weight)
  end subroutine
  subroutine ridge_class_cv_csc_matrix_fit(self,x,y,sample_weight,class_weight)
    class(ridge_classifier_cv),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    call ridge_class_cv_sparse_matrix_fit(self,csr_from_csc(x),y,sample_weight,class_weight)
  end subroutine
  subroutine ridge_class_cv_csc_scalar_matrix(self,x,y,sample_weight,class_weight)
    class(ridge_classifier_cv),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),intent(in)::sample_weight
    real(dp),optional,intent(in)::class_weight(:)
    call ridge_class_cv_csc_matrix_fit(self,x,y,spread(sample_weight,1,x%n_rows),class_weight)
  end subroutine
  function ridge_class_csc_decision(self,x)result(values)
    class(ridge_classifier),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    values=self%decision_function(csr_from_csc(x))
  end function
  function ridge_class_csc_predict(self,x)result(values)
    class(ridge_classifier),intent(in)::self
    type(csc_matrix),intent(in)::x
    integer,allocatable::values(:)
    values=self%predict(csr_from_csc(x))
  end function
  function ridge_class_csc_predict_matrix(self,x)result(values)
    class(ridge_classifier),intent(in)::self
    type(csc_matrix),intent(in)::x
    integer,allocatable::values(:,:)
    values=self%predict_matrix(csr_from_csc(x))
  end function
  real(dp)function ridge_class_csc_score(self,x,y,sample_weight)result(score)
    class(ridge_classifier),intent(in)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    score=self%score(csr_from_csc(x),y,sample_weight)
  end function
  real(dp)function ridge_class_csc_matrix_score(self,x,y,sample_weight)result(score)
    class(ridge_classifier),intent(in)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    score=self%score(csr_from_csc(x),y,sample_weight)
  end function
  function ridge_class_solver_options(self)result(options)
    class(ridge_classifier),intent(in)::self
    type(ridge_solver_options)::options
    options%solver=self%solver;options%tol=self%tol;options%max_iter=self%max_iter
    options%random_state=self%random_state;options%positive=self%positive
  end function
  subroutine ridge_class_dense_refit(self,x,y,w)
    class(ridge_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:),w(:)
    type(ridge_solution)::fit
    fit=fit_ridge_estimator(x,y,[self%alpha],ridge_class_solver_options(self),self%fit_intercept,w)
    self%coef_=fit%coefficients;self%intercept_=fit%intercept
    self%solver_=fit%solver;self%n_iter_=fit%n_iter
    self%n_features_in_=size(x,2);self%rank_=0
  end subroutine
  subroutine ridge_class_scalar_vector(self,x,y,sample_weight,class_weight)
    class(ridge_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),intent(in)::sample_weight
    real(dp),optional,intent(in)::class_weight(:)
    call self%fit(x,y,spread(sample_weight,1,size(x,1)),class_weight)
  end subroutine
  subroutine ridge_class_scalar_matrix(self,x,y,sample_weight,class_weight)
    class(ridge_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),intent(in)::sample_weight
    real(dp),optional,intent(in)::class_weight(:)
    call self%fit(x,y,spread(sample_weight,1,size(x,1)),class_weight)
  end subroutine
  subroutine ridge_class_sparse_scalar_vector(self,x,y,sample_weight,class_weight)
    class(ridge_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),intent(in)::sample_weight
    real(dp),optional,intent(in)::class_weight(:)
    call self%fit(x,y,spread(sample_weight,1,x%n_rows),class_weight)
  end subroutine
  subroutine ridge_class_sparse_scalar_matrix(self,x,y,sample_weight,class_weight)
    class(ridge_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),intent(in)::sample_weight
    real(dp),optional,intent(in)::class_weight(:)
    call self%fit(x,y,spread(sample_weight,1,x%n_rows),class_weight)
  end subroutine
  subroutine ridge_class_csc_scalar_vector(self,x,y,sample_weight,class_weight)
    class(ridge_classifier),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),intent(in)::sample_weight
    real(dp),optional,intent(in)::class_weight(:)
    call self%fit(x,y,spread(sample_weight,1,x%n_rows),class_weight)
  end subroutine
  subroutine ridge_class_csc_scalar_matrix(self,x,y,sample_weight,class_weight)
    class(ridge_classifier),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),intent(in)::sample_weight
    real(dp),optional,intent(in)::class_weight(:)
    call self%fit(x,y,spread(sample_weight,1,x%n_rows),class_weight)
  end subroutine
  subroutine ridge_class_cv_controls(self)
    class(ridge_classifier_cv),intent(in)::self
    call require(ieee_is_finite(self%tol),'RidgeClassifierCV does not expose base classifier solver controls')
    call require(self%solver=='auto'.and.self%tol==1.e-4_dp.and.self%max_iter==-1.and. &
      self%random_state==0.and..not.self%positive.and.self%copy_x, &
      'RidgeClassifierCV does not expose base classifier solver controls')
  end subroutine
end module
