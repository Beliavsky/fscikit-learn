! Sparse RidgeGCV: sklearn 1.6.1 linear_model/_ridge.py (BSD-3-Clause).
! Original CSR traversal and typed integration are MIT. See THIRD_PARTY_NOTICES.md.
module sklearn_sparse_ridge_cv
  use sklearn_symmetric_eigh,only:symmetric_eigh
  use sklearn_common,only:dp,require,check_x
  use sklearn_sparse,only:csr_matrix
  use sklearn_linear_model,only:linear_regression
  use sklearn_named_metrics,only:is_regression_scorer,named_regression_score
  use sklearn_ieee_math,only:ieee_total,ieee_mean,ieee_quotient,ieee_product,ieee_difference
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
    real(dp),intent(in)::y(:),alphas(:)
    real(dp),intent(out)::alpha_best,best_score
    real(dp),allocatable,intent(out)::scores(:)
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),optional,allocatable,intent(out)::cv_results(:,:)
    character(*),optional,intent(in)::scoring,gcv_mode
    real(dp),allocatable::w(:),sw(:),xm(:),b(:),g(:,:),q(:,:),eig(:),inverse(:),rhs(:),beta(:),row(:)
    real(dp),allocatable::centered(:,:)
    real(dp),allocatable::dual(:),diagonal(:),errors(:),pred(:),best_coef(:),projected(:),a(:,:),means_dot(:)
    real(dp)::mass,ym,score,ratio,center,dot_value
    integer::n,p,d,i,j,k,l,h,best,intercept_dim,nullspace_dim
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
    mass=ieee_total(w);sw=sqrt(w);xm=0;ym=0
    call require(ieee_is_finite(mass),'RidgeCV weight sum must be finite')
    if(model%fit_intercept)then
      call require(mass>0,'RidgeCV needs positive total weight')
      if(present(dense))then
        do j=1,p
          xm(j)=ieee_mean(dense(:,j),w)
        enddo
      else
        do i=1,n
          do k=x%indptr(i),x%indptr(i+1)-1
            xm(x%indices(k))=xm(x%indices(k))+w(i)*x%data(k)
          enddo
        enddo
        xm=xm/mass
      endif
      ym=ieee_mean(y,w)
    endif
    b=(y-ym)*sw
    call require(all(ieee_is_finite(b)).and.all(ieee_is_finite(xm)),'RidgeCV weighted data overflow')
    gram=n<=p
    if(present(gcv_mode))then
      call require(gcv_mode=='auto'.or.gcv_mode=='eigen'.or.gcv_mode=='svd','invalid RidgeCV gcv_mode')
      if(gcv_mode=='eigen')gram=.true.
      if(gcv_mode=='svd')gram=.false.
    endif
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
      ! Pairwise sparse row products need only one dense row buffer. Duplicate
      ! entries are summed before taking products, and the input stays unchanged.
      allocate(means_dot(n));means_dot=0
      do i=1,n
        row=0
        do k=x%indptr(i),x%indptr(i+1)-1
          row(x%indices(k))=row(x%indices(k))+x%data(k)
        enddo
        means_dot(i)=dot_product(row,xm)
        do j=1,i
          dot_value=0
          do k=x%indptr(j),x%indptr(j+1)-1
            dot_value=dot_value+row(x%indices(k))*x%data(k)
          enddo
          g(i,j)=sw(i)*sw(j)*dot_value;g(j,i)=g(i,j)
        enddo
      enddo
      center=dot_product(xm,xm)
      do i=1,n
        do j=1,n
          g(i,j)=g(i,j)+sw(i)*sw(j)*(center-means_dot(i)-means_dot(j))
          if(model%fit_intercept)g(i,j)=g(i,j)+sw(i)*sw(j)
        enddo
      enddo
    else
      ! Covariance storage is O(p**2), with O(p) row workspace; no n-by-p
      ! dense design or centered sparse copy is allocated.
      do i=1,n
        do k=x%indptr(i),x%indptr(i+1)-1
          j=x%indices(k);rhs(j)=rhs(j)+x%data(k)*sw(i)*b(i)
          do h=x%indptr(i),x%indptr(i+1)-1
            l=x%indices(h);g(j,l)=g(j,l)+w(i)*x%data(k)*x%data(h)
          enddo
        enddo
      enddo
      do j=1,p
        g(j,:p)=g(j,:p)-mass*xm(j)*xm
      enddo
      rhs(:p)=rhs(:p)-xm*dot_product(sw,b)
      if(model%fit_intercept)then
        g(d,d)=mass;rhs(d)=dot_product(sw,b)
      endif
    endif
    call require(all(ieee_is_finite(g)).and.all(ieee_is_finite(rhs)),'RidgeCV sparse Gram overflow')
    call symmetric_eigh(g,eig,q)
    intercept_dim=0
    if(model%fit_intercept)then
      if(gram)then
        projected=matmul(transpose(q),sw/sqrt(mass))
        intercept_dim=maxloc(abs(projected),dim=1)
      else
        intercept_dim=maxloc(abs(q(d,:)),dim=1)
      endif
    endif
    if(gram)rhs=matmul(transpose(q),b)
    allocate(scores(size(alphas)))
    if(present(cv_results))allocate(cv_results(n,size(alphas)))
    best=1
    do l=1,size(alphas)
      inverse=1/(eig+alphas(l))
      if(nullspace_dim>0)inverse(:nullspace_dim)=0
      if(model%fit_intercept)then
        if(gram)then
          inverse(intercept_dim)=0
        else
          inverse(intercept_dim)=1/eig(intercept_dim)
        endif
      endif
      if(gram)then
        dual=matmul(q,inverse*rhs);diagonal=matmul(q*q,inverse)
      else
        a=matmul(q*spread(inverse,1,d),transpose(q));beta=matmul(a,rhs)
        do i=1,n
          row=-xm
          do k=x%indptr(i),x%indptr(i+1)-1
            row(x%indices(k))=row(x%indices(k))+x%data(k)
          enddo
          projected(:p)=sw(i)*row
          if(model%fit_intercept)projected(d)=sw(i)
          dual(i)=(b(i)-dot_product(projected,beta))/alphas(l)
          diagonal(i)=(1-dot_product(projected,matmul(a,projected)))/alphas(l)
        enddo
      endif
      do i=1,n
        ratio=ieee_quotient(dual(i),diagonal(i));errors(i)=ieee_product(ratio,ratio)
        pred(i)=ieee_difference(b(i),ratio)
        if(present(sample_weight))pred(i)=ieee_quotient(pred(i),sw(i))
        pred(i)=ieee_difference(pred(i),-ym)
      enddo
      if(criterion=='auto')then
        score=-ieee_mean(errors)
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
        best_coef=matmul(transpose(centered),dual)
      else if(gram)then
        best_coef=0
        do i=1,n
          do k=x%indptr(i),x%indptr(i+1)-1
            j=x%indices(k);best_coef(j)=best_coef(j)+x%data(k)*sw(i)*dual(i)
          enddo
        enddo
      else
        best_coef=beta(:p)
      endif
    enddo
    alpha_best=alphas(best);best_score=scores(best)
    model%coef_=best_coef;model%intercept_=ym-dot_product(xm,best_coef);model%rank_=0
    call ieee_set_status(saved_status)
  end subroutine
end module
