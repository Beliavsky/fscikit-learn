! sklearn 1.6.1 _glm/_newton_solver.py and _linear_loss.py (BSD).
! Native typed dense/CSR Hessian, gauge and fallback adapters are MIT.
module sklearn_logistic_newton_cholesky
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_logistic_lbfgs,only:logistic_raw_prediction,logistic_loss_gradient,logistic_lbfgs_solve
  use sklearn_logistic_newton_cg,only:logistic_cg_loss_gradient,logistic_weighted_rows
  use sklearn_symmetric_solve,only:symmetric_step
  use sklearn_glm_lbfgs,only:glm_suspend_ieee,glm_restore_ieee
  use sklearn_boosting_loss,only:numpy_sum=>boosting_sum
  use sklearn_kernel_dispatch,only:kernel_blas_dot,kernel_blas_inner_product,kernel_blas_transpose_column
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::logistic_cholesky_gradient_hessian,logistic_newton_cholesky_solve
contains
  subroutine logistic_cholesky_gradient_hessian(point,raw,target,weight,alpha,g,h,warning,dense,sparse)
    real(dp),intent(in)::point(:,:),raw(:,:),weight(:),alpha
    integer,intent(in)::target(:)
    real(dp),intent(out)::g(:,:),h(:,:)
    logical,intent(out)::warning
    real(dp),optional,intent(in)::dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    real(dp)::curve(size(weight),size(point,1)),hp(size(weight)),sw(size(weight)),mass,loss
    integer::p,c,q,k,l,j
    logical::halting(size(ieee_all)),raised(size(ieee_all))
    call glm_suspend_ieee(halting,raised)
    c=size(point,1);q=size(point,2);p=0
    if(present(dense))p=size(dense,2)
    if(present(sparse))p=sparse%n_cols
    call require(all(shape(h)==[c*q,c*q]),'logistic Cholesky Hessian shape mismatch')
    call logistic_cg_loss_gradient(point,target,weight,alpha,loss,g,dense,sparse,curve,raw)
    h=0;warning=.false.;mass=numpy_sum(weight);sw=weight/mass
    if(c==1)then
      warning=numpy_sum(merge(weight,0._dp,curve(:,1)<=0))/mass>.25_dp
      if(warning)then
        call glm_restore_ieee(halting,raised);return
      end if
      hp=abs(curve(:,1));call fill_block(1,1,hp)
    else
      do k=1,c
        hp=curve(:,k)*(1-curve(:,k))*sw;call fill_block(k,k,hp)
        do l=k+1,c
          hp=-curve(:,k)*curve(:,l)*sw;call fill_block(k,l,hp)
          ! Source copies the feature block in this orientation, including
          ! its last-bit sandwich asymmetry, instead of re-symmetrizing it.
          do j=1,q
            h(l::c,k+(j-1)*c)=h(k::c,l+(j-1)*c)
          end do
        end do
      end do
    end if
    if(alpha>0)then
      do j=1,c*p
        h(j,j)=h(j,j)+alpha
      end do
    end if
    call glm_restore_ieee(halting,raised)
  contains
    subroutine fill_block(k,l,scale)
      integer,intent(in)::k,l
      real(dp),intent(in)::scale(:)
      type(csr_matrix)::hx
      real(dp)::block(p,p),cross(p)
      integer::i,a,b,j,m,ia,ib
      block=0;cross=0
      if(present(dense))then
        do m=1,p
          do j=1,p
            block(j,m)=kernel_blas_dot(dense(:,j),scale*dense(:,m),p,p,j,m)
          end do
          cross(m)=kernel_blas_transpose_column(dense(:,m),scale,m,p)
        end do
      else
        hx=logistic_weighted_rows(sparse,scale)
        do i=1,sparse%n_rows
          do a=sparse%indptr(i),sparse%indptr(i+1)-1
            m=sparse%indices(a)
            do b=hx%indptr(i),hx%indptr(i+1)-1
              j=hx%indices(b);block(j,m)=block(j,m)+sparse%data(a)*hx%data(b)
            end do
            cross(m)=cross(m)+sparse%data(a)*scale(i)
          end do
        end do
      end if
      do m=1,p
        ib=l+(m-1)*c
        do j=1,p
          ia=k+(j-1)*c;h(ia,ib)=block(j,m)
        end do
      end do
      if(q>p)then
        do j=1,p
          h(k+(j-1)*c,l+p*c)=cross(j)
          h(k+p*c,l+(j-1)*c)=cross(j)
        end do
        h(k+p*c,l+p*c)=numpy_sum(scale)
      end if
    end subroutine
  end subroutine

  subroutine logistic_newton_cholesky_solve(point,target,weight,alpha,tol,max_iter,n_iter,converged,message,dense,sparse)
    real(dp),intent(inout)::point(:,:)
    integer,intent(in)::target(:),max_iter
    real(dp),intent(in)::weight(:),alpha,tol
    integer,intent(out)::n_iter
    logical,intent(out)::converged
    character(*),intent(out)::message
    real(dp),optional,intent(in)::dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    real(dp),allocatable::w(:),g(:),h(:,:),step(:),old(:),old_g(:),reduced_step(:),product(:),matrix(:,:)
    real(dp),allocatable::raw(:,:),delta(:,:),trial_raw(:,:)
    integer,allocatable::active(:)
    real(dp)::loss,old_loss,gd,rate,improvement,rcond,decrement,mean
    integer::c,columns,q,p,iteration,ls,lb_iterations,j,k,m
    logical::warning,ok,accepted,bias,halting(size(ieee_all)),raised(size(ieee_all))
    character(32)::reason
    character(128)::lb_message
    call require(present(dense).neqv.present(sparse),'logistic Cholesky needs exactly one input matrix')
    c=size(point,1);columns=size(point,2)
    call require(c>0.and.columns>0.and.int(c,int64)*columns<=huge(q),'logistic Cholesky coefficient capacity exceeded')
    q=c*columns
    call require(int(q,int64)*q<=huge(q),'logistic Cholesky Hessian capacity exceeded')
    p=0
    if(present(dense))p=size(dense,2)
    if(present(sparse))p=sparse%n_cols
    bias=columns>p
    allocate(w(q),g(q),h(q,q),step(q),old(q),old_g(q),product(q),matrix(c,columns))
    allocate(raw(size(target),c),delta(size(target),c),trial_raw(size(target),c))
    call glm_suspend_ieee(halting,raised)
    w=reshape(point,[q]);call logistic_raw_prediction(point,raw,dense,sparse)
    call logistic_cg_loss_gradient(point,target,weight,alpha,loss,matrix,dense,sparse,raw_prediction=raw)
    if(c>1.and.alpha==0)then
      active=pack([(j,j=1,q)],mod([(j,j=1,q)],c)/=0)
    else if(c>1.and.bias)then
      active=[(j,j=1,q-1)]
    else
      active=[(j,j=1,q)]
    end if
    allocate(reduced_step(size(active)))
    iteration=1;converged=.false.;reason='';message='Newton-Cholesky iteration limit'
    do while(iteration<=max_iter)
      call logistic_cholesky_gradient_hessian(reshape(w,[c,columns]),raw,target,weight,alpha,matrix,h,warning,dense,sparse)
      g=reshape(matrix,[q])
      if(warning)then
        reason='pointwise curvature';exit
      end if
      if(c>1.and.alpha==0)then
        do j=c,q,c
          w(j)=0;g(j)=0;h(j,:)=0;h(:,j)=0
        end do
      else if(c>1.and.bias)then
        w(q)=0;g(q)=0;h(q,:)=0;h(:,q)=0
      end if
      call symmetric_step(h(active,active),g(active),reduced_step,rcond,ok)
      if(.not.ok)then
        reason='singular/ill-conditioned';exit
      end if
      step=0;step(active)=reduced_step;gd=kernel_blas_inner_product(g,step)
      if(gd>0)then
        reason='non-descent';exit
      end if
      old=w;old_g=g;old_loss=loss;rate=1;accepted=.false.
      call logistic_raw_prediction(reshape(step,[c,columns]),delta,dense,sparse)
      do ls=0,20
        w=old+rate*step;trial_raw=raw+rate*delta
        call logistic_loss_gradient(reshape(w,[c,columns]),target,weight,alpha,loss,matrix,dense,sparse,trial_raw)
        g=reshape(matrix,[q]);improvement=loss-old_loss
        accepted=improvement<=rate*.00048828125_dp*gd
        if(.not.accepted.and.abs(improvement)<=abs(old_loss*16*epsilon(1._dp))) &
          accepted=numpy_sum(abs(g))<numpy_sum(abs(old_g))
        if(accepted)exit
        rate=rate*.5_dp
      end do
      if(.not.accepted)then
        reason='line-search';exit
      end if
      raw=trial_raw
      do j=1,q
        product(j)=kernel_blas_transpose_column(h(:,j),step,j,q)
      end do
      decrement=kernel_blas_inner_product(product,step)
      converged=maxval(abs(g))<=tol.and..5_dp*decrement<=tol
      iteration=iteration+1
      if(converged)then
        message='Newton-Cholesky converged';exit
      end if
    end do
    if(len_trim(reason)>0)then
      point=reshape(w,[c,columns])
      call logistic_lbfgs_solve(point,target,weight,alpha,tol,max_iter-iteration,lb_iterations,converged,lb_message, &
        dense,sparse,uncapped_iterations=.true.)
      w=reshape(point,[q]);iteration=iteration+lb_iterations
      message='Newton-Cholesky->L-BFGS '//trim(reason)//': '//trim(lb_message)
    end if
    n_iter=iteration-1;point=reshape(w,[c,columns])
    if(c>1.and.alpha==0)then
      do j=1,columns
        mean=numpy_sum(point(:,j))/c;point(:,j)=point(:,j)-mean
      end do
    else if(c>1.and.bias)then
      mean=numpy_sum(point(:,columns))/c;point(:,columns)=point(:,columns)-mean
    end if
    call glm_restore_ieee(halting,raised)
  end subroutine
end module
