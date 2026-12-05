! sklearn 1.6.1 linear_model/_linear_loss.py, _logistic.py and _loss/_loss.pyx.tp.
! BSD-3-Clause translated contracts; native typed integration is MIT.
module sklearn_logistic_lbfgs
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_boosting_loss,only:numpy_sum=>boosting_sum
  use sklearn_kernel_dispatch,only:kernel_blas_dot,kernel_blas_inner_product,kernel_blas_transpose_column
  use sklearn_glm_lbfgs,only:glm_suspend_ieee,glm_restore_ieee
  use lbfgsb_module,only:setulb
  use,intrinsic::iso_c_binding,only:c_double
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::logistic_loss_gradient,logistic_lbfgs_solve,logistic_raw_prediction
  interface
    function logistic_log1p(x)bind(C,name='log1p')result(value)
      import c_double
      real(c_double),value::x
      real(c_double)::value
    end function
  end interface
contains
  subroutine logistic_raw_prediction(point,raw,dense,sparse)
    real(dp),intent(in)::point(:,:)
    real(dp),intent(out)::raw(:,:)
    real(dp),optional,intent(in)::dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    integer::i,j,k,p,c
    c=size(point,1)
    if(present(dense))then
      p=size(dense,2)
      do j=1,c
        do i=1,size(raw,1)
          raw(i,j)=kernel_blas_dot(dense(i,:),point(j,:p),size(raw,1),c,i,j)
        end do
      end do
    else
      p=sparse%n_cols;raw=0
      do i=1,sparse%n_rows
        do k=sparse%indptr(i),sparse%indptr(i+1)-1
          do j=1,c
            raw(i,j)=raw(i,j)+sparse%data(k)*point(j,sparse%indices(k))
          end do
        end do
      end do
    end if
    if(size(point,2)>p)raw=raw+spread(point(:,p+1),1,size(raw,1))
  end subroutine
  subroutine logistic_loss_gradient(point,target,weight,alpha,loss,g,dense,sparse,raw_prediction)
    real(dp),intent(in)::point(:,:),weight(:),alpha
    integer,intent(in)::target(:)
    real(dp),intent(out)::loss,g(:,:)
    real(dp),optional,intent(in)::dense(:,:),raw_prediction(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    real(dp)::raw(size(target),size(point,1)),gradient(size(target),size(point,1)),value(size(target))
    real(dp)::probs(size(point,1)),mass,v,t,largest,total,y
    logical::halting(size(ieee_all)),raised(size(ieee_all))
    integer::i,j,k,p,c
    call glm_suspend_ieee(halting,raised)
    p=0;if(present(dense))p=size(dense,2)
    if(present(sparse))p=sparse%n_cols
    c=size(point,1)
    if(present(raw_prediction))then
      raw=raw_prediction
    else
      call logistic_raw_prediction(point,raw,dense,sparse)
    end if
    do i=1,size(target)
      if(c==1)then
        ! HalfBinomialLoss's joint loss/gradient branches avoid cancellation
        ! and overflow in both tails, including nonfinite optimizer trials.
        v=raw(i,1);y=real(target(i),dp)
        if(v<=-37)then
          t=exp(v);value(i)=t-y*v;gradient(i,1)=t-y
        else if(v<=-2)then
          t=exp(v);value(i)=logistic_log1p(t)-y*v
          gradient(i,1)=((1-y)*t-y)/(1+t)
        else if(v<=18)then
          t=exp(-v);value(i)=logistic_log1p(t)+(1-y)*v
          gradient(i,1)=((1-y)-y*t)/(1+t)
        else
          t=exp(-v);value(i)=t+(1-y)*v
          gradient(i,1)=((1-y)-y*t)/(1+t)
        end if
      else
        largest=maxval(raw(i,:));total=0
        do j=1,c
          probs(j)=exp(raw(i,j)-largest);total=total+probs(j)
        end do
        value(i)=log(total)+largest
        do j=1,c
          if(target(i)==j-1)value(i)=value(i)-raw(i,j)
          gradient(i,j)=probs(j)/total-merge(1._dp,0._dp,target(i)==j-1)
        end do
      end if
      value(i)=value(i)*weight(i);gradient(i,:)=gradient(i,:)*weight(i)
    end do
    mass=numpy_sum(weight);loss=numpy_sum(value)/mass
    loss=loss+0.5_dp*alpha*kernel_blas_inner_product(reshape(point(:,:p),[c*p]),reshape(point(:,:p),[c*p]))
    gradient=gradient/mass;g=0
    if(present(dense))then
      do j=1,p
        do k=1,c
          if(c==1)then
            g(k,j)=kernel_blas_transpose_column(dense(:,j),gradient(:,k),j,p)
          else
            g(k,j)=kernel_blas_dot(gradient(:,k),dense(:,j),c,p,k,j)
          end if
        end do
      end do
    else
      do i=1,size(target)
        do k=sparse%indptr(i),sparse%indptr(i+1)-1
          j=sparse%indices(k);g(:,j)=g(:,j)+sparse%data(k)*gradient(i,:)
        end do
      end do
    end if
    g(:,:p)=g(:,:p)+alpha*point(:,:p)
    if(size(point,2)>p)then
      do j=1,c
        ! Axis-zero reduction of Source's C-contiguous pointwise gradient.
        if(c==1)then
          g(j,p+1)=numpy_sum(gradient(:,j))
        else
          total=0
          do i=1,size(target)
            total=total+gradient(i,j)
          end do
          g(j,p+1)=total
        end if
      end do
    end if
    call glm_restore_ieee(halting,raised)
  end subroutine
  subroutine logistic_lbfgs_solve(point,target,weight,alpha,tol,max_iter,n_iter,converged,message,dense,sparse,uncapped_iterations)
    real(dp),intent(inout)::point(:,:)
    integer,intent(in)::target(:),max_iter
    real(dp),intent(in)::weight(:),alpha,tol
    integer,intent(out)::n_iter
    logical,intent(out)::converged
    character(*),intent(out)::message
    real(dp),optional,intent(in)::dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    logical,optional,intent(in)::uncapped_iterations
    integer,parameter::memory=10
    real(dp),allocatable::w(:),g(:),gradient(:,:),wa(:),lower(:),upper(:)
    integer,allocatable::iwa(:),nbd(:)
    real(dp)::dsave(29),loss
    integer::isave(44),q,c,features,evaluations
    logical::lsave(4),halting(size(ieee_all)),raised(size(ieee_all))
    character(60)::task,csave
    call require(present(dense).neqv.present(sparse),'logistic solver requires exactly one input matrix')
    call require(size(weight)==size(target),'logistic solver weight length mismatch')
    c=size(point,1);features=size(point,2)
    call require(c>=1.and.features>=1,'logistic solver coefficient matrix is empty')
    call require(int(c,int64)*features<=huge(q),'logistic coefficient count exceeds integer capacity')
    q=c*features
    call require(int(q,int64)*(2*memory+5)+11*memory**2+8*memory<=huge(q),'logistic optimizer exceeds integer capacity')
    allocate(w(q),g(q),gradient(c,features),wa(2*memory*q+5*q+11*memory**2+8*memory),lower(q),upper(q),iwa(3*q),nbd(q))
    w=reshape(point,[q]);nbd=0;lower=0;upper=0;wa=0;iwa=0;isave=0;dsave=0;lsave=.false.;csave='';task='START';loss=0;g=0
    n_iter=0;evaluations=0
    call glm_suspend_ieee(halting,raised)
    do
      call setulb(q,memory,w,lower,upper,nbd,loss,g,64._dp,tol,wa,iwa,task,-1,csave,lsave,isave,dsave, &
        ScipyNorm=.true.,MaxLineSearch=50)
      if(task(:2)=='FG')then
        point=reshape(w,[c,features])
        call logistic_loss_gradient(point,target,weight,alpha,loss,gradient,dense,sparse)
        g=reshape(gradient,[q])
        evaluations=evaluations+1
      else if(task(:5)=='NEW_X')then
        n_iter=n_iter+1
        if(n_iter>=max_iter)then
          task='STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT'
        else if(evaluations>15000)then
          task='STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT'
        end if
      else
        exit
      end if
    end do
    point=reshape(w,[c,features])
    if(present(uncapped_iterations))then
      if(.not.uncapped_iterations)n_iter=min(n_iter,max_iter)
    else
      n_iter=min(n_iter,max_iter)
    end if
    call glm_restore_ieee(halting,raised)
    converged=task(:4)=='CONV';message=task
  end subroutine
end module
