program reference_categorical_signed_driver
  use sklearn_categorical_nb,only:categorical_nb
  use sklearn_common,only:dp,require
  implicit none
  type(categorical_nb)::model
  real(dp),allocatable::x(:,:),q(:,:),query(:,:),w(:),qw(:),prior(:),saved(:)
  integer,allocatable::y(:),truth(:),classes(:),minima(:)
  integer::cases,c,k,p,m,stages,force,fitprior,fixed,op,n,i,j,s
  read(*,*)cases
  do c=1,cases
    model=categorical_nb()
    read(*,*)k,p,m,stages,model%alpha,force,fitprior,fixed,model%min_categories
    model%force_alpha=force/=0;model%fit_prior=fitprior/=0
    allocate(classes(k),minima(p),q(m,p),truth(m),qw(m))
    read(*,*)classes;read(*,*)minima
    if(any(minima>0))model%min_categories_per_feature=minima
    if(fixed/=0)then
      allocate(prior(k));read(*,*)prior;model%class_prior=prior;deallocate(prior)
    end if
    do i=1,m
      read(*,*)q(i,:),truth(i),qw(i)
    end do
    do s=1,stages
      read(*,*)op,n;allocate(x(n,p),w(n),y(n))
      do i=1,n
        read(*,*)x(i,:),y(i),w(i)
      end do
      saved=w
      if(op==0)then
        call model%fit(x,y,w)
      else
        call model%partial_fit(x,y,classes,w)
      end if
      query=q
      do j=1,p
        query(:,j)=modulo(query(:,j),real(size(model%category_count_(j)%values,2),dp))
      end do
      print *,'BEGIN',c,s
      call emit('classes',real(model%classes_,dp));call emit('class_count',model%class_count_)
      call emit('prior',model%class_log_prior_);call emit('categories',real(model%n_categories_,dp))
      call emit('features',[real(model%n_features_in_,dp)])
      do j=1,p
        call table('count',j,model%category_count_(j)%values)
        call table('feature',j,model%feature_log_prob_(j)%values)
      end do
      call matrix('joint',model%joint_log_likelihood(query));call matrix('logp',model%predict_log_proba(query))
      call matrix('proba',model%predict_proba(query));call emit('prediction',real(model%predict(query),dp))
      call emit('score',[model%score(query,truth,qw)]);call emit('ordinary',[model%score(query,truth)])
      print *,'END'
      call require(all(w==saved),'categorical signed weights changed')
      deallocate(x,w,y)
    end do
    deallocate(classes,minima,q,truth,qw)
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
  subroutine table(prefix,index,values)
    character(*),intent(in)::prefix
    integer,intent(in)::index
    real(dp),intent(in)::values(:,:)
    character(32)::name
    write(name,'(a,i0)')prefix,index
    call matrix(trim(name),values)
  end subroutine
end program
