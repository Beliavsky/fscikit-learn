! Sparse RidgeGCV: sklearn 1.6.1 linear_model/_ridge.py (BSD-3-Clause).
! Original CSR traversal and typed integration are MIT. See THIRD_PARTY_NOTICES.md.
module sklearn_sparse_ridge_cv
  use sklearn_symmetric_eigh,only:symmetric_eigh
  use sklearn_ridge_sparse_moments,only:ridge_row_scale,ridge_sparse_product,ridge_sparse_mean,ridge_numpy_sum
  use sklearn_ridge_preprocess,only:ridge_target_mean,ridge_dense_means
  use sklearn_blas_reduction,only:ddot_lanes
  use sklearn_numpy_matvec,only:numpy_matvec
  use sklearn_ridge_eigen_diagonal,only:ridge_eigen_diagonal
  use sklearn_ridge_covariance_product,only:ridge_covariance_product
  use sklearn_common,only:dp,require,check_x
  use sklearn_sparse,only:csr_matrix
  use sklearn_linear_model,only:linear_regression
  use sklearn_named_metrics,only:is_regression_scorer,named_regression_score
  use sklearn_ieee_math,only:ieee_quotient,ieee_product,ieee_difference
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  implicit none
  private
  public::sparse_ridge_loo,dense_ridge_eigen_loo
contains
  subroutine sparse_ridge_loo(model,x,y,alphas,alpha_best,best_score,scores,sample_weight,cv_results,scoring,gcv_mode)
    class(linear_regression),intent(inout)::model
    type(csr_matrix),target,intent(in)::x
    real(dp),intent(in)::y(:),alphas(:)
    real(dp),intent(out)::alpha_best,best_score
    real(dp),allocatable,intent(out)::scores(:)
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),optional,allocatable,intent(out)::cv_results(:,:)
    character(*),optional,intent(in)::scoring,gcv_mode
    call ridge_spectral_loo(model,y,alphas,alpha_best,best_score,scores,sample_weight,cv_results,scoring,gcv_mode,sparse=x)
  end subroutine
  subroutine dense_ridge_eigen_loo(model,x,y,alphas,alpha_best,best_score,scores,sample_weight,cv_results,scoring)
    class(linear_regression),intent(inout)::model
    real(dp),intent(in)::x(:,:),y(:),alphas(:)
    real(dp),intent(out)::alpha_best,best_score
    real(dp),allocatable,intent(out)::scores(:)
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),optional,allocatable,intent(out)::cv_results(:,:)
    character(*),optional,intent(in)::scoring
    call ridge_spectral_loo(model,y,alphas,alpha_best,best_score,scores,sample_weight,cv_results,scoring,'eigen',dense=x)
  end subroutine
  subroutine ridge_spectral_loo(model,y,alphas,alpha_best,best_score,scores,sample_weight,cv_results,scoring,gcv_mode,sparse,dense)
    class(linear_regression),intent(inout)::model
    type(csr_matrix),optional,target,intent(in)::sparse
    real(dp),optional,intent(in)::dense(:,:)
    type(csr_matrix),pointer::x
    type(csr_matrix),target::scaled
    real(dp),intent(in)::y(:),alphas(:)
    real(dp),intent(out)::alpha_best,best_score
    real(dp),allocatable,intent(out)::scores(:)
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),optional,allocatable,intent(out)::cv_results(:,:)
    character(*),optional,intent(in)::scoring,gcv_mode
    real(dp),allocatable::w(:),sw(:),xm(:),b(:),g(:,:),q(:,:),eig(:),inverse(:),rhs(:),beta(:),row(:)
    real(dp),allocatable::centered(:,:)
    real(dp),allocatable::dual(:),diagonal(:),errors(:),pred(:),best_coef(:),projected(:),a(:,:),means_dot(:)
    real(dp)::mass,scale_mass,ym,score,ratio,center,dot_value
    integer::n,p,d,i,j,k,l,best,intercept_dim,nullspace_dim
    logical::gram
    character(64)::criterion
    type(ieee_status_type)::saved_status
    call ieee_get_status(saved_status);call ieee_set_halting_mode(ieee_all,.false.)
    if(present(dense))then
      call check_x(dense);n=size(dense,1);p=size(dense,2)
    else
      call require(present(sparse),'RidgeCV spectral design missing')
      x=>sparse;call x%validate();n=x%n_rows;p=x%n_cols
      call require(all(ieee_is_finite(x%data)),'RidgeCV sparse data must be finite')
    endif
    call require(n>0.and.p>0.and.size(y)==n,'RidgeCV spectral dimensions mismatch')
    call check_x(reshape(y,[n,1]))
    call require(size(alphas)>0,'RidgeCV needs candidate alphas')
    call require(all(ieee_is_finite(alphas)).and.all(alphas>0),'RidgeCV LOO alphas must be positive and finite')
    criterion='auto';if(present(scoring))criterion=scoring
    call require(criterion=='auto'.or.is_regression_scorer(criterion),'invalid RidgeCV LOO scoring')
    allocate(w(n),sw(n),xm(p),b(n),dual(n),diagonal(n),errors(n),pred(n),best_coef(p))
    w=1
    if(present(sample_weight))then
      call require(size(sample_weight)==n,'RidgeCV sample weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)).and.all(sample_weight>=0),'invalid RidgeCV sample weights')
      w=sample_weight
    endif
    mass=ridge_numpy_sum(w);sw=sqrt(w);xm=0;ym=0
    call require(ieee_is_finite(mass),'RidgeCV weight sum must be finite')
    if(model%fit_intercept)then
      call require(mass>0,'RidgeCV needs positive total weight')
      if(present(sample_weight))then
        if(present(dense))xm=ridge_dense_means(dense,w)
        ym=ridge_target_mean(y,w)
      else
        if(present(dense))xm=ridge_dense_means(dense)
        ym=ridge_target_mean(y)
      endif
    endif
    b=(y-ym)*sw
    call require(all(ieee_is_finite(b)).and.all(ieee_is_finite(xm)),'RidgeCV weighted data overflow')
    gram=n<=p
    if(present(gcv_mode))then
      call require(gcv_mode=='auto'.or.gcv_mode=='eigen'.or.gcv_mode=='svd','invalid RidgeCV gcv_mode')
      if(gcv_mode=='eigen')gram=.true.
      if(gcv_mode=='svd')gram=.false.
    endif
    scale_mass=ddot_lanes(sw,sw)
    if(.not.present(dense))then
      if(present(sample_weight))then
        scaled=ridge_row_scale(x,sw);x=>scaled
      end if
      if(model%fit_intercept)xm=ridge_sparse_mean(x,sw,scale_mass,gram)
    end if
    nullspace_dim=0
    if(.not.gram)nullspace_dim=max(0,p-n)
    d=n
    if(.not.gram)d=p+merge(1,0,model%fit_intercept)
    allocate(g(d,d),q(d,d),eig(d),inverse(d),rhs(d),beta(d),projected(d),row(p))
    g=0;rhs=0
    if(present(dense))then
      call require(gram,'dense spectral fitting requires the eigen Gram route')
      centered=(dense-spread(xm,1,n))*spread(sw,2,p)
      g=matmul(centered,transpose(centered))
      if(model%fit_intercept)g=g+spread(sw,2,n)*spread(sw,1,n)
    else if(gram)then
      g=ridge_sparse_product(x,.true.)
      if(model%fit_intercept)then
        allocate(means_dot(n));means_dot=0
        do i=1,n
          do k=x%indptr(i),x%indptr(i+1)-1
            means_dot(i)=means_dot(i)+x%data(k)*xm(x%indices(k))
          end do
        end do
        center=ddot_lanes(xm,xm)
        do i=1,n
          do j=1,n
            g(i,j)=g(i,j)+(sw(i)*sw(j))*center
            g(i,j)=g(i,j)-sw(i)*means_dot(j)
            g(i,j)=g(i,j)-sw(j)*means_dot(i)
            g(i,j)=g(i,j)+sw(i)*sw(j)
          end do
        end do
      end if
    else
      g(:p,:p)=ridge_sparse_product(x,.false.)
      if(model%fit_intercept)then
        do j=1,p
          do i=1,p;g(i,j)=g(i,j)-scale_mass*(xm(i)*xm(j));end do
        end do
      end if
      do i=1,n
        do k=x%indptr(i),x%indptr(i+1)-1
          j=x%indices(k);rhs(j)=rhs(j)+x%data(k)*b(i)
        end do
      end do
      if(model%fit_intercept)then
        dot_value=ddot_lanes(sw,b);rhs(:p)=rhs(:p)-xm*dot_value
        g(d,d)=scale_mass;rhs(d)=ddot_lanes(b,sw)
      end if
    endif
    call require(all(ieee_is_finite(g)).and.all(ieee_is_finite(rhs)),'RidgeCV sparse Gram overflow')
    call symmetric_eigh(g,eig,q)
    if(nullspace_dim>0)then
      eig=eig(nullspace_dim+1:);q=q(:,nullspace_dim+1:)
    end if
    intercept_dim=0
    if(model%fit_intercept)then
      if(gram)then
        projected=numpy_matvec(q,sw/sqrt(scale_mass),transposed=.true.)
        intercept_dim=maxloc(abs(projected),dim=1)
      else
        intercept_dim=maxloc(abs(q(d,:)),dim=1)
      endif
    endif
    if(gram)rhs=numpy_matvec(q,b,transposed=.true.)
    allocate(scores(size(alphas)))
    if(present(cv_results))allocate(cv_results(n,size(alphas)))
    best=1
    do l=1,size(alphas)
      inverse=1/(eig+alphas(l))
      if(model%fit_intercept)then
        if(gram)then
          inverse(intercept_dim)=0
        else
          inverse(intercept_dim)=1/eig(intercept_dim)
        endif
      endif
      if(gram)then
        dual=numpy_matvec(q,inverse*rhs);diagonal=ridge_eigen_diagonal(q,inverse)
      else
        a=ridge_covariance_product(q,inverse);beta=numpy_matvec(a,rhs,c_order=.true.)
        center=0;if(model%fit_intercept)center=ddot_lanes(xm,beta(:p))
        do i=1,n
          dot_value=0;row=0
          do k=x%indptr(i),x%indptr(i+1)-1
            dot_value=dot_value+x%data(k)*beta(x%indices(k))
            row(x%indices(k))=row(x%indices(k))+x%data(k)
          end do
          if(model%fit_intercept)then
            dot_value=dot_value-sw(i)*center+beta(d)*sw(i)
            row=row-xm*sw(i)
          end if
          projected(:p)=row
          if(model%fit_intercept)projected(d)=sw(i)
          dual(i)=(b(i)-dot_value)/alphas(l)
          diagonal(i)=(1-ridge_numpy_sum(matmul(projected,a)*projected))/alphas(l)
        enddo
      endif
      do i=1,n
        ratio=ieee_quotient(dual(i),diagonal(i));errors(i)=ieee_product(ratio,ratio)
        pred(i)=ieee_difference(b(i),ratio)
        if(present(sample_weight))pred(i)=ieee_quotient(pred(i),sw(i))
        pred(i)=ieee_difference(pred(i),-ym)
      enddo
      if(criterion=='auto')then
        score=-ridge_numpy_sum(errors)/real(n,dp)
        if(present(cv_results))cv_results(:,l)=errors
      else
        call require(all(ieee_is_finite(pred)),'RidgeCV scoring predictions contain NaN or infinity')
        score=named_regression_score(criterion,y,pred,sample_weight)
        if(present(cv_results))cv_results(:,l)=pred
      endif
      scores(l)=score
      if(l>1)then
        if(ieee_is_nan(score).or.ieee_is_nan(scores(best)))cycle
        if(score<=scores(best))cycle
      endif
      best=l
      if(present(dense))then
        best_coef=numpy_matvec(centered,dual,transposed=.true.,c_order=.true.)
      else
        best_coef=0
        do i=1,n
          do k=x%indptr(i),x%indptr(i+1)-1
            j=x%indices(k);best_coef(j)=best_coef(j)+x%data(k)*dual(i)
          enddo
        enddo
      endif
    enddo
    alpha_best=alphas(best);best_score=scores(best)
    model%coef_=best_coef;model%intercept_=ym-ddot_lanes(xm,best_coef);model%rank_=0
    call ieee_set_status(saved_status)
  end subroutine
end module
