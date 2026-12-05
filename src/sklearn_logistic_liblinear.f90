! sklearn 1.6.1 svm/src/liblinear/{linear.cpp,tron.cpp} (BSD).
! Original typed CSR adapters are MIT; retained LIBLINEAR/sklearn notices apply.
module sklearn_logistic_liblinear
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_kernel_dispatch,only:dot=>kernel_blas_inner_product
  use sklearn_glm_lbfgs,only:glm_suspend_ieee,glm_restore_ieee
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_fma,ieee_is_finite
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::logistic_liblinear_solve
contains
  ! x already contains any synthetic intercept column. y is -1/+1, in
  ! LIBLINEAR class-grouped row order. cost includes C and class/sample weights.
  subroutine logistic_liblinear_solve(x,y,cost,solver,tol,max_iter,rng,w,iterations,converged)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:),cost(:),tol
    integer,intent(in)::solver,max_iter
    type(legacy_random_state),intent(inout)::rng
    real(dp),allocatable,intent(out)::w(:)
    integer,intent(out)::iterations
    logical,intent(out)::converged
    real(dp)::primal_tol
    integer::positive
    logical::halting(size(ieee_all)),raised(size(ieee_all))
    call require(x%n_rows==size(y).and.size(cost)==size(y),'LIBLINEAR logistic row mismatch')
    call require(x%n_rows>0.and.x%n_cols>0,'LIBLINEAR logistic requires a nonempty design')
    call require(all(abs(y)==1),'LIBLINEAR logistic targets must be -1/+1')
    call require(tol>0.and.max_iter>=0,'invalid LIBLINEAR logistic controls')
    call require(any(solver==[0,6,7]),'unsupported LIBLINEAR logistic solver code')
    call glm_suspend_ieee(halting,raised)
    positive=count(y>0)
    primal_tol=tol*real(max(min(positive,size(y)-positive),1),dp)/size(y)
    select case(solver)
    case(0)
      call primal_tron(x,y,cost,primal_tol,max_iter,w,iterations)
    case(6)
      call primal_l1(x,y,cost,primal_tol,max_iter,rng,w,iterations)
    case(7)
      call dual_l2(x,y,cost,tol,max_iter,rng,w,iterations)
    end select
    converged=iterations<max_iter
    call glm_restore_ieee(halting,raised)
  end subroutine

  subroutine x_times(x,w,z)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::w(:)
    real(dp),intent(out)::z(:)
    integer::i,k
    z=0
    do i=1,x%n_rows
      do k=x%indptr(i),x%indptr(i+1)-1
        z(i)=z(i)+w(x%indices(k))*x%data(k)
      end do
    end do
  end subroutine
  subroutine xt_times(x,z,w)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::z(:)
    real(dp),intent(out)::w(:)
    integer::i,k,j
    w=0
    do i=1,x%n_rows
      do k=x%indptr(i),x%indptr(i+1)-1
        j=x%indices(k);w(j)=w(j)+z(i)*x%data(k)
      end do
    end do
  end subroutine
  subroutine l2_function(x,y,cost,w,loss,raw)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:),cost(:),w(:)
    real(dp),intent(out)::loss,raw(:)
    real(dp)::yz
    integer::i
    call x_times(x,w,raw);loss=0
    do i=1,size(w)
      loss=loss+w(i)*w(i)
    end do
    loss=loss/2
    do i=1,size(y)
      yz=y(i)*raw(i)
      if(yz>=0)then
        loss=loss+cost(i)*log(1+exp(-yz))
      else
        loss=loss+cost(i)*(-yz+log(1+exp(yz)))
      end if
    end do
  end subroutine
  subroutine l2_gradient(x,y,cost,w,raw,g,curvature)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:),cost(:),w(:),raw(:)
    real(dp),intent(out)::g(:),curvature(:)
    real(dp)::z(size(y)),probability
    integer::i
    do i=1,size(y)
      probability=1/(1+exp(-y(i)*raw(i)))
      curvature(i)=probability*(1-probability)
      z(i)=cost(i)*(probability-1)*y(i)
    end do
    call xt_times(x,z,g);g=w+g
  end subroutine
  subroutine l2_hv(x,cost,curvature,v,hv)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::cost(:),curvature(:),v(:)
    real(dp),intent(out)::hv(:)
    real(dp)::z(x%n_rows)
    call x_times(x,v,z);z=cost*curvature*z
    call xt_times(x,z,hv);hv=v+hv
  end subroutine
  subroutine tron_cg(x,cost,curvature,g,delta,s,r)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::cost(:),curvature(:),g(:),delta
    real(dp),intent(out)::s(:),r(:)
    real(dp)::direction(size(g)),hv(size(g)),rtr,next,alpha,beta,tolerance,sd,ss,dd,rad
    integer::j
    s=0;r=-g;direction=r;tolerance=.1_dp*norm2(g);rtr=dot(r,r)
    do
      if(norm2(r)<=tolerance)exit
      call l2_hv(x,cost,curvature,direction,hv)
      call require(all(ieee_is_finite(hv)),'LIBLINEAR logistic nonfinite Hessian product')
      alpha=rtr/dot(direction,hv)
      call require(ieee_is_finite(alpha),'LIBLINEAR logistic invalid CG curvature')
      do j=1,size(s)
        s(j)=ieee_fma(alpha,direction(j),s(j))
      end do
      if(norm2(s)>delta)then
        do j=1,size(s)
          s(j)=ieee_fma(-alpha,direction(j),s(j))
        end do
        sd=dot(s,direction);ss=dot(s,s);dd=dot(direction,direction)
        rad=sqrt(sd*sd+dd*(delta*delta-ss))
        if(sd>=0)then
          alpha=(delta*delta-ss)/(sd+rad)
        else
          alpha=(rad-sd)/dd
        end if
        do j=1,size(s)
          s(j)=ieee_fma(alpha,direction(j),s(j));r(j)=ieee_fma(-alpha,hv(j),r(j))
        end do
        exit
      end if
      do j=1,size(s)
        r(j)=ieee_fma(-alpha,hv(j),r(j))
      end do
      next=dot(r,r);beta=next/rtr;direction=beta*direction;direction=direction+r;rtr=next
    end do
  end subroutine
  subroutine primal_tron(x,y,cost,tol,max_iter,w,iterations)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:),cost(:),tol
    integer,intent(in)::max_iter
    real(dp),allocatable,intent(out)::w(:)
    integer,intent(out)::iterations
    real(dp)::g(x%n_cols),s(x%n_cols),r(x%n_cols),candidate(x%n_cols),raw(x%n_rows),curvature(x%n_rows)
    real(dp)::loss,trial,delta,initial_norm,gnorm,gs,predicted,actual,snorm,alpha
    integer::it
    allocate(w(x%n_cols));w=0
    call l2_function(x,y,cost,w,loss,raw);call l2_gradient(x,y,cost,w,raw,g,curvature)
    delta=norm2(g);initial_norm=delta;gnorm=delta;it=1
    call require(ieee_is_finite(loss).and.ieee_is_finite(gnorm),'LIBLINEAR logistic nonfinite initial objective/gradient')
    do while(it<=max_iter.and.gnorm>tol*initial_norm)
      call tron_cg(x,cost,curvature,g,delta,s,r)
      candidate=w+s;gs=dot(g,s);predicted=-.5_dp*(gs-dot(s,r))
      call l2_function(x,y,cost,candidate,trial,raw)
      call require(ieee_is_finite(trial),'LIBLINEAR logistic nonfinite trial objective')
      actual=loss-trial;snorm=norm2(s)
      if(it==1)delta=min(delta,snorm)
      if(trial-loss-gs<=0)then
        alpha=4
      else
        alpha=max(.25_dp,-.5_dp*(gs/(trial-loss-gs)))
      end if
      if(actual<1.e-4_dp*predicted)then
        delta=min(max(alpha,.25_dp)*snorm,.5_dp*delta)
      else if(actual<.25_dp*predicted)then
        delta=max(.25_dp*delta,min(alpha*snorm,.5_dp*delta))
      else if(actual<.75_dp*predicted)then
        delta=max(.25_dp*delta,min(alpha*snorm,4*delta))
      else
        delta=max(delta,min(alpha*snorm,4*delta))
      end if
      if(actual>1.e-4_dp*predicted)then
        it=it+1;w=candidate;loss=trial
        call l2_gradient(x,y,cost,w,raw,g,curvature);gnorm=norm2(g)
        if(gnorm<=tol*initial_norm)exit
      end if
      if(loss<-1.e32_dp)exit
      if(abs(actual)<=0.and.predicted<=0)exit
      if(abs(actual)<=1.e-12_dp*abs(loss).and.abs(predicted)<=1.e-12_dp*abs(loss))exit
    end do
    iterations=it-1
  end subroutine

  integer function bounded(rng,n)result(value)
    type(legacy_random_state),intent(inout)::rng
    integer,intent(in)::n
    integer(int64)::product,low,threshold
    threshold=modulo(4294967296_int64,int(n,int64))
    do
      product=rng%raw_uint32()*int(n,int64);low=iand(product,int(z'FFFFFFFF',int64))
      if(low>=threshold)exit
    end do
    value=int(ishft(product,-32))
  end function
  subroutine dual_l2(x,y,cost,tol,max_iter,rng,w,iterations)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:),cost(:),tol
    integer,intent(in)::max_iter
    type(legacy_random_state),intent(inout)::rng
    real(dp),allocatable,intent(out)::w(:)
    integer,intent(out)::iterations
    real(dp)::norms(size(y)),alpha(2,size(y)),inner_eps,inner_min,maximum,a,b,c,z,old,gp,gpp,trial,value
    integer::order(size(y)),i,j,k,s,swap,first,second,sign,newton_iterations,inner
    allocate(w(x%n_cols));w=0;norms=0;order=[(i,i=1,size(y))]
    inner_eps=.01_dp;inner_min=min(1.e-8_dp,tol);iterations=0
    do i=1,size(y)
      alpha(1,i)=min(.001_dp*cost(i),1.e-8_dp);alpha(2,i)=cost(i)-alpha(1,i)
      do k=x%indptr(i),x%indptr(i+1)-1
        value=x%data(k);j=x%indices(k);norms(i)=norms(i)+value*value
        w(j)=w(j)+y(i)*alpha(1,i)*value
      end do
    end do
    do while(iterations<max_iter)
      do i=1,size(y)
        j=i+bounded(rng,size(y)-i+1);swap=order(i);order(i)=order(j);order(j)=swap
      end do
      newton_iterations=0;maximum=0
      do s=1,size(y)
        i=order(s);c=cost(i);a=norms(i);b=0
        do k=x%indptr(i),x%indptr(i+1)-1
          b=b+w(x%indices(k))*x%data(k)
        end do
        b=b*y(i);first=1;second=2;sign=1
        if(.5_dp*a*(alpha(2,i)-alpha(1,i))+b<0)then
          first=2;second=1;sign=-1
        end if
        old=alpha(first,i);z=old
        if(c-z<.5_dp*c)z=.1_dp*z
        gp=a*(z-old)+sign*b+log(z/(c-z));maximum=max(maximum,abs(gp));inner=0
        do while(inner<=100)
          if(abs(gp)<inner_eps)exit
          gpp=a+c/(c-z)/z;trial=z-gp/gpp
          if(trial<=0)then
            z=z*.1_dp
          else
            z=trial
          end if
          gp=a*(z-old)+sign*b+log(z/(c-z));newton_iterations=newton_iterations+1;inner=inner+1
        end do
        if(inner>0)then
          alpha(first,i)=z;alpha(second,i)=c-z
          do k=x%indptr(i),x%indptr(i+1)-1
            j=x%indices(k);w(j)=w(j)+sign*(z-old)*y(i)*x%data(k)
          end do
        end if
      end do
      iterations=iterations+1
      if(maximum<tol)exit
      if(newton_iterations<=size(y)/10)inner_eps=max(inner_min,.1_dp*inner_eps)
    end do
  end subroutine

  subroutine primal_l1(x,y,cost,tol,max_iter,rng,w,iterations)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:),cost(:),tol
    integer,intent(in)::max_iter
    type(legacy_random_state),intent(inout)::rng
    real(dp),allocatable,intent(out)::w(:)
    integer,intent(out)::iterations
    type(csr_matrix)::columns
    real(dp),parameter::nu=1.e-12_dp
    real(dp),allocatable::diagonal(:),gradient(:),wpd(:),negative(:),xd(:),ew(:),next_ew(:),tau(:),curve(:)
    integer,allocatable::order(:),cursor(:)
    real(dp)::inner_eps,norm,next_norm,initial_violation,old_max,maximum,violation_sum,qp_old,qp_max,qp_sum
    real(dp)::tmp,g,gp,gn,violation,h,z,delta,negative_change,condition,ex,tau_tmp
    integer::n,d,i,j,k,s,active,qp_active,inner,no_change,swap,ls
    n=x%n_rows;d=x%n_cols
    columns%n_rows=d;columns%n_cols=n;allocate(columns%indptr(d+1),cursor(d));columns%indptr=0
    do k=1,size(x%data)
      j=x%indices(k);columns%indptr(j+1)=columns%indptr(j+1)+1
    end do
    columns%indptr(1)=1
    do j=1,d
      columns%indptr(j+1)=columns%indptr(j+1)+columns%indptr(j)
    end do
    allocate(columns%indices(size(x%data)),columns%data(size(x%data)));cursor=columns%indptr(:d)
    do i=1,n
      do k=x%indptr(i),x%indptr(i+1)-1
        j=x%indices(k);s=cursor(j);columns%indices(s)=i;columns%data(s)=x%data(k);cursor(j)=s+1
      end do
    end do
    allocate(w(d),diagonal(d),gradient(d),wpd(d),negative(d),xd(n),ew(n),next_ew(n),tau(n),curve(n),order(d))
    w=0;wpd=0;negative=0;ew=0;order=[(j,j=1,d)];norm=0
    do j=1,d
      do k=columns%indptr(j),columns%indptr(j+1)-1
        i=columns%indices(k);ew(i)=ew(i)+w(j)*columns%data(k)
        if(y(i)==-1)negative(j)=negative(j)+cost(i)*columns%data(k)
      end do
    end do
    ew=exp(ew)
    do i=1,n
      tau_tmp=1/(1+ew(i));tau(i)=cost(i)*tau_tmp;curve(i)=cost(i)*ew(i)*tau_tmp*tau_tmp
    end do
    inner_eps=1;initial_violation=-1;old_max=huge(1._dp);iterations=0;no_change=0
    do while(iterations<max_iter)
      maximum=0;violation_sum=0;active=d;s=1
      do while(s<=active)
        j=order(s);diagonal(j)=nu;tmp=0
        do k=columns%indptr(j),columns%indptr(j+1)-1
          i=columns%indices(k);z=columns%data(k)
          diagonal(j)=diagonal(j)+z*z*curve(i);tmp=tmp+z*tau(i)
        end do
        gradient(j)=-tmp+negative(j);gp=gradient(j)+1;gn=gradient(j)-1;violation=0
        if(w(j)==0)then
          if(gp<0)then
            violation=-gp
          else if(gn>0)then
            violation=gn
          else if(gp>old_max/n.and.gn<-old_max/n)then
            swap=order(s);order(s)=order(active);order(active)=swap;active=active-1;cycle
          end if
        else if(w(j)>0)then
          violation=abs(gp)
        else
          violation=abs(gn)
        end if
        maximum=max(maximum,violation);violation_sum=violation_sum+violation;s=s+1
      end do
      if(iterations==0)initial_violation=violation_sum
      if(violation_sum<=tol*initial_violation.or.no_change>=10)exit
      no_change=no_change+1;inner=0;qp_old=huge(1._dp);qp_active=active;xd=0
      do while(inner<1000)
        qp_max=0;qp_sum=0
        do j=1,qp_active
          i=j+bounded(rng,qp_active-j+1);swap=order(i);order(i)=order(j);order(j)=swap
        end do
        s=1
        do while(s<=qp_active)
          j=order(s);h=diagonal(j);g=gradient(j)+(wpd(j)-w(j))*nu
          do k=columns%indptr(j),columns%indptr(j+1)-1
            i=columns%indices(k);g=g+columns%data(k)*curve(i)*xd(i)
          end do
          gp=g+1;gn=g-1;violation=0
          if(wpd(j)==0)then
            if(gp<0)then
              violation=-gp
            else if(gn>0)then
              violation=gn
            else if(gp>qp_old/n.and.gn<-qp_old/n)then
              swap=order(s);order(s)=order(qp_active);order(qp_active)=swap;qp_active=qp_active-1;cycle
            end if
          else if(wpd(j)>0)then
            violation=abs(gp)
          else
            violation=abs(gn)
          end if
          if(gp<h*wpd(j))then
            z=-gp/h
          else if(gn>h*wpd(j))then
            z=-gn/h
          else
            z=-wpd(j)
          end if
          if(abs(z)>=1.e-12_dp)then
            z=min(max(z,-10._dp),10._dp);no_change=0
            qp_max=max(qp_max,violation);qp_sum=qp_sum+violation;wpd(j)=wpd(j)+z
            do k=columns%indptr(j),columns%indptr(j+1)-1
              i=columns%indices(k);xd(i)=xd(i)+columns%data(k)*z
            end do
          end if
          s=s+1
        end do
        inner=inner+1
        if(qp_sum<=inner_eps*initial_violation)then
          if(qp_active==active)exit
          qp_active=active;qp_old=huge(1._dp);cycle
        end if
        qp_old=qp_max
      end do
      delta=0;next_norm=0
      do j=1,d
        delta=delta+gradient(j)*(wpd(j)-w(j))
        if(wpd(j)/=0)next_norm=next_norm+abs(wpd(j))
      end do
      delta=delta+(next_norm-norm);negative_change=0
      do i=1,n
        if(y(i)==-1)negative_change=negative_change+cost(i)*xd(i)
      end do
      ls=0
      do while(ls<20)
        condition=next_norm-norm+negative_change-.01_dp*delta
        do i=1,n
          ex=exp(xd(i));next_ew(i)=ew(i)*ex
          condition=condition+cost(i)*log((1+next_ew(i))/(ex+next_ew(i)))
        end do
        if(condition<=0)then
          norm=next_norm;w=wpd;ew=next_ew
          do i=1,n
            tau_tmp=1/(1+ew(i));tau(i)=cost(i)*tau_tmp;curve(i)=cost(i)*ew(i)*tau_tmp*tau_tmp
          end do
          exit
        else
          next_norm=0
          do j=1,d
            wpd(j)=(w(j)+wpd(j))*.5_dp
            if(wpd(j)/=0)next_norm=next_norm+abs(wpd(j))
          end do
          delta=delta*.5_dp;negative_change=negative_change*.5_dp;xd=xd*.5_dp
        end if
        ls=ls+1
      end do
      if(ls>=20)then
        ew=0
        do j=1,d
          if(w(j)==0)cycle
          do k=columns%indptr(j),columns%indptr(j+1)-1
            i=columns%indices(k);ew(i)=ew(i)+w(j)*columns%data(k)
          end do
        end do
        ew=exp(ew)
        ! Source intentionally leaves tau/D from the last accepted iterate.
      end if
      if(inner==1)inner_eps=inner_eps*.25_dp
      iterations=iterations+1;old_max=maximum
    end do
  end subroutine
end module
