! Internal weighted linear fitting; sklearn linear_model/_base.py and _ridge.py (BSD).
! See THIRD_PARTY_NOTICES.md and LICENSES/scikit-learn-COPYING.
module sklearn_weighted_linear
  use sklearn_common, only: dp,require,dense_svd,check_xy,check_x
  use sklearn_linear_model, only: linear_regression,ridge
  use sklearn_named_metrics,only:is_regression_scorer,named_regression_score
  use sklearn_nnls, only: positive_least_squares
  use sklearn_economy_svd,only:economy_svd_right
  use sklearn_ridge_preprocess,only:ridge_target_mean,ridge_dense_means
  use sklearn_ridge_sparse_moments,only:ridge_numpy_sum
  use sklearn_blas_reduction,only:ddot_lanes
  use sklearn_numpy_matvec,only:numpy_matvec
  use,intrinsic::ieee_exceptions
  use sklearn_ieee_math, only: ieee_difference,ieee_product,ieee_quotient,ieee_total,ieee_mean
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan
  implicit none
  private
  public :: weighted_linear,weighted_ridge_loo
contains
  subroutine weighted_linear(model,x,y,w,alpha)
    class(linear_regression), intent(inout) :: model
    real(dp), intent(in) :: x(:,:),y(:),w(:),alpha
    real(dp) :: xc(size(x,1),size(x,2)),yc(size(y)),xm(size(x,2)),ym
    real(dp), allocatable :: u(:,:),s(:),v(:,:)
    real(dp) :: projection(size(x,2))
    real(dp) :: mass,scale,cutoff,limit,saved_alpha
    real(dp),allocatable::saved_penalties(:)
    integer :: i,j
    select type(model)
    type is(linear_regression)
      if(ieee_is_finite(alpha))then
        if(alpha==0)then
          call model%fit(x,y,sample_weight=w);return
        end if
      end if
    type is(ridge)
      call require(ieee_is_finite(alpha),'bagging ridge alpha must be finite')
      call require(alpha>=0,'bagging ridge alpha must be nonnegative')
      if(ieee_is_finite(model%alpha))then
        if(alpha==model%alpha)then
          call model%fit(x,y,sample_weight=w);return
        end if
      end if
      saved_alpha=model%alpha
      if(allocated(model%alpha_per_target))then
        saved_penalties=model%alpha_per_target;deallocate(model%alpha_per_target)
      end if
      model%alpha=alpha;call model%fit(x,y,sample_weight=w);model%alpha=saved_alpha
      if(allocated(saved_penalties))model%alpha_per_target=saved_penalties
      return
    end select
    call check_xy(x,size(y));call check_x(reshape(y,[size(y),1]))
    call require(size(w)==size(y),'bagging linear weight length mismatch')
    call require(all(ieee_is_finite(w)),'bagging linear weights must be finite')
    call require(ieee_is_finite(alpha),'bagging ridge alpha must be finite')
    call require(alpha>=0,'bagging ridge alpha must be nonnegative')
    call require(all(w>=0),'bagging linear weights must be nonnegative')
    mass=ieee_total(w)
    call require(ieee_is_finite(mass),'bagging linear weight sum must be finite')
    xm=0; ym=0
    if(model%fit_intercept) then
      call require(mass>0,'bagging linear weights must have a positive sum')
      do j=1,size(x,2)
        xm(j)=ieee_mean(x(:,j),w)
      end do
      ym=ieee_mean(y,w)
    end if
    call require(all(ieee_is_finite(xm)).and.ieee_is_finite(ym),'bagging linear weighted centering overflow')
    do i=1,size(y)
      scale=sqrt(w(i)); yc(i)=ieee_product(ieee_difference(y(i),ym),scale)
      do j=1,size(x,2)
        xc(i,j)=ieee_product(ieee_difference(x(i,j),xm(j)),scale)
      end do
    end do
    call require(all(ieee_is_finite(xc)).and.all(ieee_is_finite(yc)),'bagging linear rescaling overflow')
    limit=sqrt(huge(1._dp))/sqrt(real(max(size(x,1),size(x,2)),dp))/4
    call require(maxval(abs(xc))<=limit.and.maxval(abs(yc))<=limit,'bagging linear design exceeds working range')
    if(model%positive) then
      select type(model)
      type is(linear_regression)
      type is(ridge)
      class default
        call require(.false.,'weighted positive linear fit requires LinearRegression or Ridge')
      end select
      call positive_least_squares(xc,yc,alpha,model%coef_)
      model%rank_=0
      do j=1,size(x,2)
        projection(j)=ieee_product(xm(j),model%coef_(j))
      end do
      model%intercept_=ieee_difference(ym,ieee_total(projection))
      call require(ieee_is_finite(model%intercept_),'positive linear intercept exceeds working range');return
    end if
    allocate(u(size(x,1),size(x,2)),s(size(x,2)),v(size(x,2),size(x,2)))
    call dense_svd(xc,s,u,v)
    cutoff=epsilon(1._dp)*max(size(x,1),size(x,2))*maxval(s)
    model%rank_=count(s>cutoff); projection=matmul(transpose(u),yc)
    do j=1,size(s)
      if(s(j)>cutoff.or.alpha>0) then
        projection(j)=ieee_quotient(ieee_product(projection(j),s(j)), &
          ieee_difference(ieee_product(s(j),s(j)),-alpha))
      else
        projection(j)=0
      end if
    end do
    model%coef_=matmul(v,projection); model%intercept_=ym-dot_product(xm,model%coef_)
  end subroutine

  subroutine weighted_ridge_loo(model,x,y,alphas,alpha_best,best_score,scores,sample_weight,cv_results,scoring)
    class(linear_regression), intent(inout) :: model
    real(dp), intent(in) :: x(:,:),y(:),alphas(:)
    real(dp), intent(out) :: alpha_best,best_score
    real(dp), allocatable, intent(out) :: scores(:)
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp), allocatable, intent(out), optional :: cv_results(:,:)
    character(*),intent(in),optional::scoring
    character(64)::criterion
    real(dp),allocatable::w(:),sw(:),a(:,:),design(:,:),b(:),xm(:),s(:),u(:,:),vt(:,:),projection(:),inverse(:)
    real(dp),allocatable::dual(:),diagonal(:),errors(:),predictions(:),best_dual(:),alignment(:)
    real(dp)::ym,total,cutoff,score,inv_alpha,ratio
    integer::i,j,best,n,p,intercept_dim
    type(ieee_status_type)::saved_status
    criterion='auto';if(present(scoring))criterion=scoring
    call require(criterion=='auto'.or.is_regression_scorer(criterion),'invalid RidgeCV LOO scoring')
    call require(.not.model%positive,'RidgeCV does not support positive coefficients')
    call check_xy(x,size(y));call check_x(reshape(y,[size(y),1]))
    call require(size(alphas)>0,'RidgeCV needs candidate alphas')
    call require(all(ieee_is_finite(alphas)),'RidgeCV alphas must be finite')
    call require(all(alphas>0),'RidgeCV LOO alphas must be positive')
    n=size(x,1);p=size(x,2)
    allocate(w(n),sw(n),a(n,p),b(n),xm(p),dual(n),diagonal(n),errors(n),predictions(n),best_dual(n))
    w=1
    if(present(sample_weight))then
      call require(size(sample_weight)==n,'RidgeCV sample weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'RidgeCV sample weights must be finite')
      call require(all(sample_weight>=0),'RidgeCV sample weights must be nonnegative')
      w=sample_weight
    end if
    call ieee_get_status(saved_status);call ieee_set_halting_mode(ieee_all,.false.)
    total=ridge_numpy_sum(w);sw=sqrt(w)
    call require(ieee_is_finite(total),'RidgeCV weight sum must be finite')
    xm=0;ym=0
    if(model%fit_intercept)then
      call require(total>0,'RidgeCV needs positive total weight')
      if(present(sample_weight))then
        xm=ridge_dense_means(x,w);ym=ridge_target_mean(y,w)
      else
        xm=ridge_dense_means(x);ym=ridge_target_mean(y)
      end if
    end if
    do i=1,n
      b(i)=ieee_product(ieee_difference(y(i),ym),sw(i))
      do j=1,p;a(i,j)=ieee_product(ieee_difference(x(i,j),xm(j)),sw(i));end do
    end do
    call require(all(ieee_is_finite(a)).and.all(ieee_is_finite(b)),'RidgeCV weighted data overflow')
    allocate(design(n,p+merge(1,0,model%fit_intercept)));design(:,:p)=a
    if(model%fit_intercept)design(:,p+1)=sw
    call economy_svd_right(design,s,vt,u)
    deallocate(design,vt)
    cutoff=epsilon(1._dp)*max(n,p)*maxval(s);model%rank_=count(s>cutoff)
    intercept_dim=0
    if(model%fit_intercept)then
      alignment=abs(numpy_matvec(u,sw/sqrt(ddot_lanes(sw,sw)),transposed=.true.))
      intercept_dim=maxloc(alignment,dim=1)
      if(s(intercept_dim)>cutoff)model%rank_=max(0,model%rank_-1)
    end if
    ! Match sklearn's augmented design and reciprocal subtraction, including
    ! observable cancellation and undefined singleton leave-one-out ratios.
    s=s*s;projection=numpy_matvec(u,b,transposed=.true.)
    allocate(inverse(size(s)),scores(size(alphas)))
    if(present(cv_results))allocate(cv_results(n,size(alphas)))
    best=1
    do j=1,size(alphas)
      inv_alpha=1._dp/alphas(j);inverse=1._dp/(s+alphas(j))-inv_alpha
      if(intercept_dim>0)inverse(intercept_dim)=-inv_alpha
      dual=numpy_matvec(u,inverse*projection)+inv_alpha*b
      do i=1,n;diagonal(i)=sum(inverse*u(i,:)**2)+inv_alpha;end do
      if(criterion=='auto')then
        errors=(dual/diagonal)**2
        if(present(cv_results))cv_results(:,j)=errors
        score=-ridge_numpy_sum(errors)/real(n,dp)
      else
        do i=1,n
          ratio=dual(i)/diagonal(i);predictions(i)=b(i)-ratio
          if(present(sample_weight))predictions(i)=predictions(i)/sw(i)
          predictions(i)=predictions(i)+ym
        end do
        call require(all(ieee_is_finite(predictions)),'RidgeCV scoring predictions contain NaN or infinity')
        if(present(cv_results))cv_results(:,j)=predictions
        score=named_regression_score(criterion,y,predictions,sample_weight)
      end if
      scores(j)=score
      if(j==1)then
        best_dual=dual
      else if(score>scores(best))then
        best=j;best_dual=dual
      end if
    end do
    alpha_best=alphas(best);best_score=scores(best)
    model%coef_=numpy_matvec(a,best_dual,transposed=.true.,c_order=.true.)
    model%intercept_=ym-ddot_lanes(xm,model%coef_)
    call ieee_set_status(saved_status)
  end subroutine
end module
