! Dense/classifier GCV follows sklearn 1.6.1 linear_model/_ridge.py (BSD).
! Original typed dense/CSR dispatch and traversal are MIT; retain source notices.
module sklearn_sparse_classifier_cv
  use sklearn_common,only:dp,require,symmetric_eigen,check_x
  use sklearn_sparse,only:csr_matrix
  use sklearn_ridge_estimator_core,only:column_means
  use sklearn_classifier_scorers,only:classifier_named_score
  use sklearn_ieee_math,only:ieee_total,ieee_mean,ieee_quotient,ieee_product,ieee_difference
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  implicit none
  private
  public::sparse_classifier_loo,dense_classifier_loo
contains
  subroutine sparse_classifier_loo(x,y,w,alphas,fit_intercept,scoring,coef,intercept,alpha_best,best_score,scores,results)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:),w(:),alphas(:)
    logical,intent(in)::fit_intercept
    character(*),intent(in)::scoring
    real(dp),allocatable,intent(out)::coef(:,:),intercept(:),scores(:)
    real(dp),intent(out)::alpha_best,best_score
    real(dp),optional,allocatable,intent(out)::results(:,:,:)
    call classifier_spectral_loo(x,y,w,alphas,fit_intercept,scoring,coef,intercept,alpha_best,best_score,scores,results)
  end subroutine
  subroutine dense_classifier_loo(x,y,w,alphas,fit_intercept,scoring,coef,intercept,alpha_best,best_score,scores,results)
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:),w(:),alphas(:)
    logical,intent(in)::fit_intercept
    character(*),intent(in)::scoring
    real(dp),allocatable,intent(out)::coef(:,:),intercept(:),scores(:)
    real(dp),intent(out)::alpha_best,best_score
    real(dp),optional,allocatable,intent(out)::results(:,:,:)
    call classifier_spectral_loo(y=y,w=w,alphas=alphas,fit_intercept=fit_intercept,scoring=scoring,coef=coef,intercept=intercept,alpha_best=alpha_best,best_score=best_score,scores=scores,results=results,dense=x)
  end subroutine
  subroutine classifier_spectral_loo(x,y,w,alphas,fit_intercept,scoring,coef,intercept,alpha_best,best_score,scores,results,dense)
    type(csr_matrix),optional,intent(in)::x
    real(dp),optional,intent(in)::dense(:,:)
    real(dp),intent(in)::y(:,:),w(:),alphas(:)
    logical,intent(in)::fit_intercept
    character(*),intent(in)::scoring
    real(dp),allocatable,intent(out)::coef(:,:),intercept(:),scores(:)
    real(dp),intent(out)::alpha_best,best_score
    real(dp),optional,allocatable,intent(out)::results(:,:,:)
    real(dp),allocatable::sw(:),xm(:),ym(:),b(:,:),g(:,:),q(:,:),eig(:),inverse(:),rhs(:,:),beta(:,:)
    real(dp),allocatable::row(:),dual(:,:),diagonal(:),errors(:,:),pred(:,:),a(:,:),projected(:),means_dot(:),centered(:,:)
    integer,allocatable::truth(:,:),guess(:,:),classes(:)
    real(dp)::mass,center,dot_value,score,ratio
    integer::n,p,outputs,d,i,j,k,l,h,t,best,intercept_dim
    logical::gram,valid
    type(ieee_status_type)::saved_status
    call ieee_get_status(saved_status);call ieee_set_halting_mode(ieee_all,.false.)
    if(present(dense))then
      call check_x(dense);n=size(dense,1);p=size(dense,2)
    else
      call require(present(x),'classifier spectral input is missing')
      call x%validate();n=x%n_rows;p=x%n_cols
      call require(all(ieee_is_finite(x%data)),'invalid classifier features')
    endif
    outputs=size(y,2)
    call require(n>0.and.p>0.and.size(y,1)==n.and.size(w)==n.and.outputs>0,'classifier GCV dimensions mismatch')
    call require(all(ieee_is_finite(w)).and.all(w>=0),'invalid classifier data/weights')
    call require(size(alphas)>0,'classifier GCV needs candidate alphas')
    call require(all(ieee_is_finite(alphas)).and.all(alphas>0),'classifier GCV alphas must be positive and finite')
    mass=ieee_total(w);call require(mass>0.and.ieee_is_finite(mass),'classifier GCV needs positive finite weight')
    sw=sqrt(w);allocate(xm(p),ym(outputs));xm=0;ym=0
    if(fit_intercept)then
      if(present(dense))then
        xm=column_means(dense,w)
      else
        do i=1,n
          do k=x%indptr(i),x%indptr(i+1)-1
            xm(x%indices(k))=xm(x%indices(k))+w(i)*x%data(k)
          enddo
        enddo
        xm=xm/mass
      endif
      ym=column_means(y,w)
    endif
    b=(y-spread(ym,1,n))*spread(sw,2,outputs)
    call require(all(ieee_is_finite(b)).and.all(ieee_is_finite(xm)),'classifier weighted data overflow')
    gram=present(dense).or.n<=p;d=n
    if(.not.gram)d=p+merge(1,0,fit_intercept)
    allocate(g(d,d),q(d,d),eig(d),inverse(d),rhs(d,outputs),beta(d,outputs),projected(d),row(p))
    allocate(dual(n,outputs),diagonal(n),errors(n,outputs),pred(n,outputs))
    g=0;rhs=0
    if(present(dense))then
      centered=(dense-spread(xm,1,n))*spread(sw,2,p)
      g=matmul(centered,transpose(centered))
      if(fit_intercept)g=g+spread(sw,2,n)*spread(sw,1,n)
    else if(gram)then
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
          if(fit_intercept)g(i,j)=g(i,j)+sw(i)*sw(j)
        enddo
      enddo
    else
      do i=1,n
        do k=x%indptr(i),x%indptr(i+1)-1
          j=x%indices(k);rhs(j,:)=rhs(j,:)+x%data(k)*sw(i)*b(i,:)
          do h=x%indptr(i),x%indptr(i+1)-1
            l=x%indices(h);g(j,l)=g(j,l)+w(i)*x%data(k)*x%data(h)
          enddo
        enddo
      enddo
      do j=1,p
        g(j,:p)=g(j,:p)-mass*xm(j)*xm
      enddo
      do t=1,outputs
        rhs(:p,t)=rhs(:p,t)-xm*dot_product(sw,b(:,t))
        if(fit_intercept)rhs(d,t)=dot_product(sw,b(:,t))
      enddo
      if(fit_intercept)g(d,d)=mass
    endif
    call require(all(ieee_is_finite(g)).and.all(ieee_is_finite(rhs)),'classifier Gram overflow')
    call symmetric_eigen(g,eig,q)
    ! scipy.linalg.eigh returns an ascending spectral basis in _RidgeGCV.
    eig=eig(d:1:-1);q=q(:,d:1:-1)
    intercept_dim=0
    if(fit_intercept)then
      if(gram)then
        projected=matmul(transpose(q),sw/sqrt(mass));intercept_dim=maxloc(abs(projected),dim=1)
      else
        intercept_dim=maxloc(abs(q(d,:)),dim=1)
      endif
    endif
    if(gram)rhs=matmul(transpose(q),b)
    allocate(scores(size(alphas)),coef(outputs,p))
    if(present(results))allocate(results(n,outputs,size(alphas)))
    truth=reshape(argmax_rows(y)-1,[n,1]);classes=[(i-1,i=1,outputs)]
    best=1
    do l=1,size(alphas)
      inverse=1/(eig+alphas(l))
      if(fit_intercept)then
        if(gram)then
          inverse(intercept_dim)=0
        else
          inverse(intercept_dim)=1/eig(intercept_dim)
        endif
      endif
      if(gram)then
        dual=matmul(q,rhs*spread(inverse,2,outputs));diagonal=matmul(q*q,inverse)
      else
        a=matmul(q*spread(inverse,1,d),transpose(q));beta=matmul(a,rhs)
        do i=1,n
          row=-xm
          do k=x%indptr(i),x%indptr(i+1)-1
            row(x%indices(k))=row(x%indices(k))+x%data(k)
          enddo
          projected(:p)=sw(i)*row
          if(fit_intercept)projected(d)=sw(i)
          dual(i,:)=(b(i,:)-matmul(projected,beta))/alphas(l)
          diagonal(i)=(1-dot_product(projected,matmul(a,projected)))/alphas(l)
        enddo
      endif
      do t=1,outputs
        do i=1,n
          ratio=ieee_quotient(dual(i,t),diagonal(i));errors(i,t)=ieee_product(ratio,ratio)
          pred(i,t)=ieee_difference(ieee_quotient(ieee_difference(b(i,t),ratio),sw(i)),-ym(t))
        enddo
      enddo
      if(scoring=='auto')then
        score=-ieee_mean(reshape(transpose(errors),[size(errors)]))
        if(present(results))results(:,:,l)=errors
      else
        guess=reshape(argmax_rows(pred)-1,[n,1])
        score=classifier_named_score(scoring,truth,guess,pred,classes,valid,w,identity=.true.)
        call require(valid,'RidgeClassifierCV scorer failed for sparse LOO responses')
        if(present(results))results(:,:,l)=pred
      endif
      scores(l)=score
      if(l>1)then
        if(ieee_is_nan(score).or.ieee_is_nan(scores(best)))cycle
        if(score<=scores(best))cycle
      endif
      best=l;coef=0
      if(present(dense))then
        coef=matmul(transpose(dual),centered)
      else
        do i=1,n
          do k=x%indptr(i),x%indptr(i+1)-1
            j=x%indices(k);coef(:,j)=coef(:,j)+x%data(k)*sw(i)*dual(i,:)
          enddo
        enddo
      endif
    enddo
    alpha_best=alphas(best);best_score=scores(best);intercept=ym-matmul(coef,xm)
    call ieee_set_status(saved_status)
  end subroutine
  function argmax_rows(a)result(ids)
    real(dp),intent(in)::a(:,:)
    integer::ids(size(a,1)),i,j,best
    do i=1,size(a,1)
      best=1
      if(.not.ieee_is_nan(a(i,1)))then
        do j=2,size(a,2)
          if(ieee_is_nan(a(i,j)))then
            best=j;exit
          endif
          if(a(i,j)>a(i,best))best=j
        enddo
      endif
      ids(i)=best
    enddo
  end function
end module
