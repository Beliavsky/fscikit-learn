! Translated sklearn 1.6.1 bundled LIBSVM sigmoid_train and multiclass_probability.
! Copyright notices retained in LICENSES/libsvm-COPYRIGHT and THIRD_PARTY_NOTICES.md.
module sklearn_svm_probability
  use sklearn_common,only:dp
  use sklearn_legacy_rng,only:legacy_random_state
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  private
  public::svm_sigmoid_train,svm_sigmoid_predict,svm_multiclass_probability,svm_bounded_random
contains
  integer function svm_bounded_random(rng,n)result(value)
    type(legacy_random_state),intent(inout)::rng
    integer,intent(in)::n
    integer(int64)::product,low,threshold
    ! sklearn newrand.h Lemire rejection. A unit bound still consumes one draw.
    threshold=modulo(4294967296_int64,int(n,int64))
    do
      product=rng%raw_uint32()*int(n,int64);low=iand(product,int(z'FFFFFFFF',int64))
      if(low>=threshold)exit
    end do
    value=int(ishft(product,-32))
  end function
  subroutine svm_sigmoid_train(decisions,labels,a,b)
    real(dp),intent(in)::decisions(:),labels(:)
    real(dp),intent(out)::a,b
    real(dp)::prior1,prior0,hi,lo,target(size(labels)),fval,f,p,q,h11,h22,h21,g1,g2,d1,d2,det,da,db,gd,step,na,nb,nf
    integer::i,iteration
    prior1=count(labels>0);prior0=size(labels)-prior1
    hi=(prior1+1)/(prior1+2);lo=1/(prior0+2)
    a=0;b=log((prior0+1)/(prior1+1));target=merge(hi,lo,labels>0);fval=0
    do i=1,size(labels)
      f=decisions(i)*a+b;fval=fval+point_objective(f,target(i))
    end do
    do iteration=1,100
      h11=1.e-12_dp;h22=1.e-12_dp;h21=0;g1=0;g2=0
      do i=1,size(labels)
        f=decisions(i)*a+b
        if(f>=0)then
          p=exp(-f)/(1+exp(-f));q=1/(1+exp(-f))
        else
          p=1/(1+exp(f));q=exp(f)/(1+exp(f))
        end if
        d2=p*q;h11=h11+decisions(i)*decisions(i)*d2;h22=h22+d2;h21=h21+decisions(i)*d2
        d1=target(i)-p;g1=g1+decisions(i)*d1;g2=g2+d1
      end do
      if(abs(g1)<1.e-5_dp.and.abs(g2)<1.e-5_dp)exit
      det=h11*h22-h21*h21;da=-(h22*g1-h21*g2)/det;db=-(-h21*g1+h11*g2)/det;gd=g1*da+g2*db;step=1
      do while(step>=1.e-10_dp)
        na=a+step*da;nb=b+step*db;nf=0
        do i=1,size(labels)
          f=decisions(i)*na+nb;nf=nf+point_objective(f,target(i))
        end do
        if(nf<fval+.0001_dp*step*gd)then
          a=na;b=nb;fval=nf;exit
        end if
        step=step/2
      end do
      if(step<1.e-10_dp)exit
    end do
  end subroutine
  real(dp)function point_objective(f,target)result(value)
    real(dp),intent(in)::f,target
    if(f>=0)then
      value=target*f+log(1+exp(-f))
    else
      value=(target-1)*f+log(1+exp(f))
    end if
  end function
  real(dp)function svm_sigmoid_predict(decision,a,b)result(value)
    real(dp),intent(in)::decision,a,b
    real(dp)::f
    f=decision*a+b
    if(f>=0)then
      value=exp(-f)/(1+exp(-f))
    else
      value=1/(1+exp(f))
    end if
  end function
  subroutine svm_multiclass_probability(r,p)
    real(dp),intent(in)::r(:,:)
    real(dp),intent(out)::p(:)
    real(dp)::q(size(p),size(p)),qp(size(p)),pqp,error,diff
    integer::k,t,j,iteration
    k=size(p);p=1._dp/k
    do t=1,k
      q(t,t)=0
      do j=1,t-1
        q(t,t)=q(t,t)+r(j,t)*r(j,t);q(t,j)=q(j,t)
      end do
      do j=t+1,k
        q(t,t)=q(t,t)+r(j,t)*r(j,t);q(t,j)=-r(j,t)*r(t,j)
      end do
    end do
    do iteration=1,max(100,k)
      pqp=0
      do t=1,k
        qp(t)=0
        do j=1,k
          qp(t)=qp(t)+q(t,j)*p(j)
        end do
        pqp=pqp+p(t)*qp(t)
      end do
      error=maxval(abs(qp-pqp));if(error<.005_dp/k)exit
      do t=1,k
        diff=(-qp(t)+pqp)/q(t,t);p(t)=p(t)+diff
        pqp=(pqp+diff*(diff*q(t,t)+2*qp(t)))/(1+diff)/(1+diff)
        do j=1,k
          qp(j)=(qp(j)+diff*q(t,j))/(1+diff);p(j)=p(j)/(1+diff)
        end do
      end do
    end do
  end subroutine
end module
