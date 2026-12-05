! sklearn 1.6.1 utils/optimize.py and linear_model/_linear_loss.py (BSD).
! SciPy 1.15.3 optimize/_linesearch.py supplies the Wolfe2/zoom contracts (BSD).
! Native matrix-free dense/CSR adapters are MIT; retained notices apply.
module sklearn_logistic_newton_cg
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_logistic_lbfgs,only:logistic_raw_prediction
  use sklearn_glm_lbfgs,only:glm_suspend_ieee,glm_restore_ieee
  use sklearn_boosting_loss,only:numpy_sum=>boosting_sum
  use sklearn_kernel_dispatch,only:kernel_blas_dot,kernel_blas_inner_product,kernel_blas_transpose_column
  use lbfgsb_module,only:dcsrch
  use,intrinsic::iso_c_binding,only:c_double
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::logistic_newton_cg_solve,logistic_cg_loss_gradient,logistic_cg_hessian_product,logistic_cg_wolfe12
  public::logistic_weighted_rows
  interface logistic_weighted_rows
    module procedure weighted_rows
  end interface
  abstract interface
    subroutine objective(x,loss,g)
      import dp
      real(dp),intent(in)::x(:)
      real(dp),intent(out)::loss,g(:)
    end subroutine
  end interface
  interface
    function cg_log1p(x)bind(C,name='log1p')result(value)
      import c_double
      real(c_double),value::x
      real(c_double)::value
    end function
  end interface
contains
  subroutine logistic_cg_loss_gradient(point,target,weight,alpha,loss,g,dense,sparse,curvature,raw_prediction)
    real(dp),intent(in)::point(:,:),weight(:),alpha
    integer,intent(in)::target(:)
    real(dp),intent(out)::loss,g(:,:)
    real(dp),optional,intent(in)::dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    real(dp),optional,intent(out)::curvature(:,:)
    real(dp),optional,intent(in)::raw_prediction(:,:)
    real(dp)::raw(size(target),size(point,1)),gp(size(target),size(point,1)),values(size(target))
    real(dp)::prob(size(point,1)),mass,t,z,largest,total,h
    logical::halting(size(ieee_all)),raised(size(ieee_all))
    integer::i,j,k,p,c
    call glm_suspend_ieee(halting,raised)
    c=size(point,1);p=0
    if(present(dense))p=size(dense,2)
    if(present(sparse))p=sparse%n_cols
    if(present(raw_prediction))then
      raw=raw_prediction
    else
      call logistic_raw_prediction(point,raw,dense,sparse)
    end if
    mass=numpy_sum(weight)
    call require(mass/=0,'logistic Newton-CG loss requires nonzero total sample weight')
    do i=1,size(target)
      if(c==1)then
        z=raw(i,1)
        if(z<=-37)then
          values(i)=exp(z)
        else if(z<=-2)then
          values(i)=cg_log1p(exp(z))
        else if(z<=18)then
          values(i)=log(1+exp(z))
        else if(z<=33.3_dp)then
          values(i)=z+exp(-z)
        else
          values(i)=z
        end if
        values(i)=values(i)-real(target(i),dp)*z
        if(z> -37)then
          t=exp(-z);gp(i,1)=((1-real(target(i),dp))-real(target(i),dp)*t)/(1+t)
          h=t/(1+t)**2
        else
          h=exp(z);gp(i,1)=h-real(target(i),dp)
        end if
        if(present(curvature))curvature(i,1)=h*weight(i)/mass
      else
        largest=maxval(raw(i,:));total=0
        do j=1,c
          prob(j)=exp(raw(i,j)-largest);total=total+prob(j)
        end do
        values(i)=log(total)+largest-raw(i,target(i)+1)
        do j=1,c
          gp(i,j)=prob(j)/total-merge(1._dp,0._dp,target(i)==j-1)
          if(present(curvature))curvature(i,j)=prob(j)/total
        end do
      end if
      values(i)=values(i)*weight(i);gp(i,:)=gp(i,:)*weight(i)/mass
    end do
    loss=numpy_sum(values)/mass+0.5_dp*alpha*kernel_blas_inner_product(reshape(point(:,:p),[c*p]),reshape(point(:,:p),[c*p]))
    g=0
    if(present(dense))then
      do j=1,p
        do k=1,c
          if(c==1)then
            g(k,j)=kernel_blas_transpose_column(dense(:,j),gp(:,k),j,p)
          else
            g(k,j)=kernel_blas_dot(gp(:,k),dense(:,j),c,p,k,j)
          end if
        end do
      end do
    else
      do i=1,size(target)
        do k=sparse%indptr(i),sparse%indptr(i+1)-1
          j=sparse%indices(k);g(:,j)=g(:,j)+sparse%data(k)*gp(i,:)
        end do
      end do
    end if
    g(:,:p)=g(:,:p)+alpha*point(:,:p)
    if(size(point,2)>p)then
      do j=1,c
        if(c==1)then
          g(j,p+1)=numpy_sum(gp(:,j))
        else
          total=0
          do i=1,size(target)
            total=total+gp(i,j)
          end do
          g(j,p+1)=total
        end if
      end do
    end if
    call glm_restore_ieee(halting,raised)
  end subroutine

  subroutine logistic_cg_hessian_product(curvature,direction,weight,alpha,result,dense,sparse,weighted_sparse)
    real(dp),intent(in)::curvature(:,:),direction(:,:),weight(:),alpha
    real(dp),intent(out)::result(:,:)
    real(dp),optional,intent(in)::dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    type(csr_matrix),optional,intent(in)::weighted_sparse
    type(csr_matrix)::weighted_copy
    real(dp)::tmp(size(weight),size(direction,1)),hx_sum(size(direction,2)),mass,t,row(size(direction,2))
    logical::halting(size(ieee_all)),raised(size(ieee_all))
    integer::i,j,k,c,p
    call glm_suspend_ieee(halting,raised)
    c=size(direction,1);p=0
    if(present(dense))p=size(dense,2)
    if(present(sparse))p=sparse%n_cols
    result=0;mass=numpy_sum(weight)
    if(c==1)then
      ! Source binary hX @ s and separate intercept cross terms. Form only
      ! a weighted row at a time, retaining O(n + p) auxiliary storage.
      tmp=0;hx_sum=0
      if(present(dense))then
        do i=1,size(weight)
          row(:p)=curvature(i,1)*dense(i,:)
          tmp(i,1)=kernel_blas_dot(row(:p),direction(1,:p),size(weight),1,i,1)
          hx_sum(:p)=hx_sum(:p)+row(:p)
        end do
        if(p==1)then
          result(1,1)=kernel_blas_inner_product(dense(:,1),curvature(:,1)*dense(:,1))*direction(1,1)
        else
          do j=1,p
            result(1,j)=kernel_blas_transpose_column(dense(:,j),tmp(:,1),j,p)
          end do
        end if
      else
        if(present(weighted_sparse))then
          call binary_sparse_product(sparse,weighted_sparse,direction(1,:p),result(1,:p),hx_sum(:p))
        else
          weighted_copy=weighted_rows(sparse,curvature(:,1))
          call binary_sparse_product(sparse,weighted_copy,direction(1,:p),result(1,:p),hx_sum(:p))
        end if
      end if
      result(1,:p)=result(1,:p)+alpha*direction(1,:p)
      if(size(direction,2)>p)then
        result(1,:p)=result(1,:p)+direction(1,p+1)*hx_sum(:p)
        result(1,p+1)=kernel_blas_inner_product(hx_sum(:p),direction(1,:p))+numpy_sum(curvature(:,1))*direction(1,p+1)
      end if
    else
      call logistic_raw_prediction(direction,tmp,dense,sparse)
      do i=1,size(weight)
        t=numpy_sum(-curvature(i,:)*tmp(i,:));tmp(i,:)=tmp(i,:)+t
        tmp(i,:)=tmp(i,:)*curvature(i,:);tmp(i,:)=tmp(i,:)*weight(i)
      end do
      if(present(dense))then
        do j=1,p
          do k=1,c
            result(k,j)=kernel_blas_dot(tmp(:,k),dense(:,j),c,p,k,j)
          end do
        end do
      else
        do i=1,size(weight)
          do k=sparse%indptr(i),sparse%indptr(i+1)-1
            j=sparse%indices(k);result(:,j)=result(:,j)+sparse%data(k)*tmp(i,:)
          end do
        end do
      end if
      result(:,:p)=result(:,:p)/mass+alpha*direction(:,:p)
      if(size(direction,2)>p)then
        do k=1,c
          t=0
          do i=1,size(weight)
            t=t+tmp(i,k)
          end do
          result(k,p+1)=t/mass
        end do
      end if
    end if
    call glm_restore_ieee(halting,raised)
  end subroutine

  function weighted_rows(x,scale)result(z)
    ! SciPy diag(scale) @ CSR: accumulate duplicate products in input order,
    ! then emit the reverse first-touch column chain, dropping exact zeros.
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::scale(:)
    type(csr_matrix)::z
    real(dp),allocatable::sums(:)
    integer,allocatable::marks(:),next(:)
    integer::i,k,j,head,dest
    z%n_rows=x%n_rows;z%n_cols=x%n_cols
    allocate(z%indptr(x%n_rows+1),z%indices(size(x%indices)),z%data(size(x%data)))
    allocate(marks(x%n_cols),next(x%n_cols),sums(x%n_cols));marks=0;dest=1
    do i=1,x%n_rows
      z%indptr(i)=dest;head=0
      if(scale(i)/=0)then
        do k=x%indptr(i),x%indptr(i+1)-1
          j=x%indices(k)
          if(marks(j)/=i)then
            marks(j)=i;next(j)=head;head=j;sums(j)=0
          end if
          sums(j)=sums(j)+scale(i)*x%data(k)
        end do
        do while(head/=0)
          j=head;head=next(j)
          if(sums(j)==0)cycle
          z%indices(dest)=j;z%data(dest)=sums(j);dest=dest+1
        end do
      end if
    end do
    z%indptr(x%n_rows+1)=dest;z%indices=z%indices(:dest-1);z%data=z%data(:dest-1)
  end function

  subroutine binary_sparse_product(x,hx,direction,result,hx_sum)
    type(csr_matrix),intent(in)::x,hx
    real(dp),intent(in)::direction(:)
    real(dp),intent(out)::result(:),hx_sum(:)
    real(dp)::tmp(x%n_rows)
    integer::i,k,j
    tmp=0;hx_sum=0;result=0
    do i=1,hx%n_rows
      do k=hx%indptr(i),hx%indptr(i+1)-1
        j=hx%indices(k);tmp(i)=tmp(i)+hx%data(k)*direction(j);hx_sum(j)=hx_sum(j)+hx%data(k)
      end do
    end do
    do i=1,x%n_rows
      do k=x%indptr(i),x%indptr(i+1)-1
        j=x%indices(k);result(j)=result(j)+x%data(k)*tmp(i)
      end do
    end do
  end subroutine

  subroutine logistic_newton_cg_solve(point,target,weight,alpha,tol,max_iter,n_iter,converged,message,dense,sparse)
    real(dp),intent(inout)::point(:,:)
    integer,intent(in)::target(:),max_iter
    real(dp),intent(in)::weight(:),alpha,tol
    integer,intent(out)::n_iter
    logical,intent(out)::converged
    character(*),intent(out)::message
    real(dp),optional,intent(in)::dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    type(csr_matrix)::weighted_sparse
    real(dp),allocatable::w(:),g(:),residual(:),search(:),step(:),ap(:),curvature(:,:),matrix(:,:)
    real(dp)::old_loss,older_loss,loss,mag,term,rr,rr_next,beta,curv,pnorm,rate,step_size,next_loss
    logical::halting(size(ieee_all)),raised(size(ieee_all)),has_older,ok
    integer::q,c,columns,inner
    call require(present(dense).neqv.present(sparse),'logistic CG requires exactly one input matrix')
    call require(size(weight)==size(target),'logistic CG weight length mismatch')
    c=size(point,1);columns=size(point,2)
    call require(c>0.and.columns>0.and.int(c,int64)*columns<=huge(q),'logistic CG coefficient size exceeds capacity')
    q=c*columns
    allocate(w(q),g(q),residual(q),search(q),step(q),ap(q),curvature(size(target),c),matrix(c,columns))
    call glm_suspend_ieee(halting,raised)
    w=reshape(point,[q]);call evaluate(w,old_loss,g)
    has_older=.false.;older_loss=0;n_iter=0;converged=.false.;message='STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT'
    do while(n_iter<max_iter)
      call logistic_cg_loss_gradient(point,target,weight,alpha,loss,matrix,dense,sparse,curvature)
      g=reshape(matrix,[q])
      if(maxval(abs(g))<=tol)then
        converged=.true.;message='CONVERGENCE: NORM OF GRADIENT <= TOL';exit
      end if
      if(c==1.and.present(sparse))weighted_sparse=weighted_rows(sparse,curvature(:,1))
      mag=numpy_sum(abs(g));term=min(.5_dp,sqrt(mag))*mag
      residual=g;search=-residual;step=0;rr=kernel_blas_inner_product(residual,residual);pnorm=rr
      do inner=0,200
        if(numpy_sum(abs(residual))<=term)exit
        if(c==1.and.present(sparse))then
          call logistic_cg_hessian_product(curvature,reshape(search,[c,columns]),weight,alpha,matrix,dense,sparse,weighted_sparse)
        else
          call logistic_cg_hessian_product(curvature,reshape(search,[c,columns]),weight,alpha,matrix,dense,sparse)
        end if
        ap=reshape(matrix,[q]);curv=kernel_blas_inner_product(search,ap)
        if(curv>=0.and.curv<=16*epsilon(1._dp)*pnorm)then
          exit
        else if(curv<0)then
          if(inner==0)step=step+(rr/curv)*search
          exit
        end if
        rate=rr/curv;step=step+rate*search;residual=residual+rate*ap
        rr_next=kernel_blas_inner_product(residual,residual);beta=rr_next/rr
        search=-residual+beta*search;pnorm=rr_next+beta**2*pnorm;rr=rr_next
      end do
      call logistic_cg_wolfe12(evaluate,w,step,g,old_loss,older_loss,has_older,step_size,next_loss,ok)
      if(.not.ok)then
        message='STOP: LINE SEARCH FAILED';exit
      end if
      w=w+step_size*step;point=reshape(w,[c,columns]);older_loss=old_loss;old_loss=next_loss;has_older=.true.
      n_iter=n_iter+1
    end do
    call glm_restore_ieee(halting,raised)
  contains
    subroutine evaluate(x,loss,gradient)
      real(dp),intent(in)::x(:)
      real(dp),intent(out)::loss,gradient(:)
      real(dp)::m(c,columns)
      call logistic_cg_loss_gradient(reshape(x,[c,columns]),target,weight,alpha,loss,m,dense,sparse)
      gradient=reshape(m,[q])
    end subroutine
  end subroutine

  subroutine logistic_cg_wolfe12(fun,x,direction,g,old_loss,older_loss,has_older,step,loss,ok,path)
    procedure(objective)::fun
    real(dp),intent(in)::x(:),direction(:),g(:),old_loss,older_loss
    logical,intent(in)::has_older
    real(dp),intent(out)::step,loss
    logical,intent(out)::ok
    integer,optional,intent(out)::path
    real(dp)::slope,derivative,gradient(size(g)),dsave(13),initial
    integer::isave(2),i
    character(60)::task
    slope=kernel_blas_inner_product(g,direction);initial=1
    if(has_older.and.slope/=0)initial=min(1._dp,1.01_dp*2*(old_loss-older_loss)/slope)
    if(initial<0)initial=1
    step=initial;loss=old_loss;derivative=slope;task='START';dsave=0;isave=0;ok=.false.
    if(present(path))path=1
    do i=1,100
      call dcsrch(loss,derivative,step,1.e-4_dp,.9_dp,1.e-14_dp,1.e-8_dp,50._dp,task,isave,dsave)
      if(.not.ieee_is_finite(step))exit
      if(task(:2)/='FG')then
        ok=task(:4)=='CONV';exit
      end if
      call fun(x+step*direction,loss,gradient);derivative=kernel_blas_inner_product(gradient,direction)
    end do
    if(ok)return
    call fun(x+direction,loss,gradient)
    if(abs(loss-old_loss)<=abs(old_loss*16*epsilon(1._dp)))then
      if(numpy_sum(abs(gradient))<numpy_sum(abs(g)))then
        step=1;ok=.true.;if(present(path))path=2
        return
      end if
    end if
    if(present(path))path=3
    call wolfe2(fun,x,direction,old_loss,slope,initial,step,loss,ok)
  end subroutine

  subroutine wolfe2(fun,x,direction,old_loss,slope,initial,step,loss,ok)
    procedure(objective)::fun
    real(dp),intent(in)::x(:),direction(:),old_loss,slope,initial
    real(dp),intent(out)::step,loss
    logical,intent(out)::ok
    real(dp)::a0,a1,f0,f1,d0,d1,gradient(size(x))
    integer::i
    a0=0;a1=initial;f0=old_loss;d0=slope;ok=.false.;step=0;loss=old_loss
    call fun(x+a1*direction,f1,gradient)
    do i=0,9
      if(a1==0)return
      if(f1>old_loss+1.e-4_dp*a1*slope.or.(f1>=f0.and.i>0))then
        call wolfe_zoom(fun,x,direction,a0,a1,f0,f1,d0,old_loss,slope,step,loss,ok);return
      end if
      d1=kernel_blas_inner_product(gradient,direction)
      if(abs(d1)<=-.9_dp*slope)then
        step=a1;loss=f1;ok=.true.;return
      end if
      if(d1>=0)then
        call wolfe_zoom(fun,x,direction,a1,a0,f1,f0,d1,old_loss,slope,step,loss,ok);return
      end if
      a0=a1;a1=2*a1;f0=f1;d0=d1;call fun(x+a1*direction,f1,gradient)
    end do
    ! scipy returns its last alpha even when expansion exhausts maxiter.
    step=a1;loss=f1;ok=.true.
  end subroutine

  subroutine wolfe_zoom(fun,x,direction,lo,hi,flo,fhi,dlo,old_loss,slope,step,loss,ok)
    procedure(objective)::fun
    real(dp),intent(in)::x(:),direction(:),lo,hi,flo,fhi,dlo,old_loss,slope
    real(dp),intent(out)::step,loss
    logical,intent(out)::ok
    real(dp)::al,ah,fl,fh,dl,rec,frec,width,a,b,trial,value,derivative,gradient(size(x))
    integer::i
    al=lo;ah=hi;fl=flo;fh=fhi;dl=dlo;rec=0;frec=old_loss;step=0;loss=old_loss;ok=.false.
    do i=0,10
      width=ah-al;a=min(al,ah);b=max(al,ah);trial=ieee_value(0._dp,ieee_quiet_nan)
      if(i>0)trial=cubic_min(al,fl,dl,ah,fh,rec,frec)
      if(.not.ieee_is_finite(trial))then
        trial=quadratic_min(al,fl,dl,ah,fh)
      else if(trial>b-.2_dp*width.or.trial<a+.2_dp*width)then
        trial=quadratic_min(al,fl,dl,ah,fh)
      end if
      if(.not.ieee_is_finite(trial))then
        trial=al+.5_dp*width
      else if(trial>b-.1_dp*width.or.trial<a+.1_dp*width)then
        trial=al+.5_dp*width
      end if
      call fun(x+trial*direction,value,gradient)
      if(value>old_loss+1.e-4_dp*trial*slope.or.value>=fl)then
        rec=ah;frec=fh;ah=trial;fh=value
      else
        derivative=kernel_blas_inner_product(gradient,direction)
        if(abs(derivative)<=-.9_dp*slope)then
          step=trial;loss=value;ok=.true.;return
        end if
        if(derivative*(ah-al)>=0)then
          rec=ah;frec=fh;ah=al;fh=fl
        else
          rec=al;frec=fl
        end if
        al=trial;fl=value;dl=derivative
      end if
    end do
  end subroutine

  real(dp)function cubic_min(a,fa,derivative,b,fb,c,fc)result(value)
    real(dp),intent(in)::a,fa,derivative,b,fb,c,fc
    real(dp)::db,dc,denom,aa,bb,radical,vb,vc
    value=ieee_value(0._dp,ieee_quiet_nan);db=b-a;dc=c-a;denom=(db*dc)**2*(db-dc)
    if(denom==0)return
    vb=fb-fa-derivative*db;vc=fc-fa-derivative*dc
    aa=(dc**2*vb-db**2*vc)/denom;bb=(-dc**3*vb+db**3*vc)/denom
    radical=bb*bb-3*aa*derivative
    if(radical<0.or.aa==0)return
    value=a+(-bb+sqrt(radical))/(3*aa)
  end function
  real(dp)function quadratic_min(a,fa,derivative,b,fb)result(value)
    real(dp),intent(in)::a,fa,derivative,b,fb
    real(dp)::db,bb
    value=ieee_value(0._dp,ieee_quiet_nan);db=b-a
    if(db==0)return
    bb=(fb-fa-derivative*db)/(db*db)
    if(bb==0)return
    value=a-derivative/(2*bb)
  end function
end module
