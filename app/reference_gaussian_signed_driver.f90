program reference_gaussian_signed_driver
  use sklearn_naive_bayes,only:gaussian_nb
  use sklearn_common,only:dp,require
  implicit none
  type(gaussian_nb)::model
  real(dp),allocatable::x(:,:),q(:,:),w(:),qw(:),prior(:),saved(:),original(:,:)
  integer,allocatable::y(:),truth(:),classes(:)
  integer::cases,c,k,p,m,stages,fixed,op,n,i,s
  read(*,*)cases
  do c=1,cases
    model=gaussian_nb()
    read(*,*)k,p,m,stages,model%var_smoothing,fixed
    allocate(classes(k),q(m,p),truth(m),qw(m));read(*,*)classes
    if(fixed/=0)then
      allocate(prior(k));read(*,*)prior;model%priors=prior;deallocate(prior)
    end if
    do i=1,m
      read(*,*)q(i,:),truth(i),qw(i)
    end do
    do s=1,stages
      read(*,*)op,n;allocate(x(n,p),w(n),y(n))
      do i=1,n
        read(*,*)x(i,:),y(i),w(i)
      end do
      saved=w;original=x
      if(op==0)then
        call model%fit(x,y,w)
      else if(op==2)then
        call model%fit(x,y)
      else if(op==3)then
        call model%partial_fit(x,y,classes)
      else
        call model%partial_fit(x,y,classes,w)
      end if
      print *,'BEGIN',c,s
      call emit('classes',real(model%classes_,dp));call emit('class_count',model%class_count_)
      call matrix('mean',model%theta_);call matrix('variance',model%var_)
      call emit('prior',model%class_prior_);call emit('epsilon',[model%epsilon_])
      call emit('features',[real(model%n_features_in_,dp)])
      call matrix('joint',model%joint_log_likelihood(q));call matrix('logp',model%predict_log_proba(q))
      call matrix('proba',model%predict_proba(q));call emit('prediction',real(model%predict(q),dp))
      call emit('score',[model%score(q,truth,qw)]);call emit('ordinary',[model%score(q,truth)])
      print *,'END'
      call require(all(w==saved).and.all(x==original),'Gaussian signed input changed')
      deallocate(x,w,y)
    end do
    deallocate(classes,q,truth,qw)
  end do
contains
  subroutine emit(name,values)
    character(*),intent(in)::name
    real(dp),intent(in)::values(:)
    print *,name,size(values)
    write(*,'(*(es26.17e3,1x))')values
  end subroutine
  subroutine matrix(name,values)
    character(*),intent(in)::name
    real(dp),intent(in)::values(:,:)
    call emit(name,reshape(values,[size(values)]))
  end subroutine
end program
