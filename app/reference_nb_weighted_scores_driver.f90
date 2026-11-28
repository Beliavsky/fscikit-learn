program reference_nb_weighted_scores_driver
  use sklearn_common,only:dp,require
  use sklearn_naive_bayes,only:gaussian_nb,categorical_nb
  implicit none
  type(gaussian_nb)::gaussian
  type(categorical_nb)::categorical
  real(dp),allocatable::x(:,:),q(:,:),w(:),qw(:,:),scores(:),saved(:),prior(:)
  integer,allocatable::y(:),truth(:),classes(:),pred(:)
  integer::cases,c,kind,k,p,n,m,stream,weighted,control,fixed,patterns,i,s,steps,first,last
  real(dp)::ordinary
  read(*,*)cases
  do c=1,cases
    gaussian=gaussian_nb();categorical=categorical_nb()
    read(*,*)kind,k,p,n,m,stream,weighted,control,fixed,patterns
    allocate(x(n,p),q(m,p),w(n),y(n),truth(m),classes(k),qw(m,patterns),scores(patterns))
    read(*,*)classes
    do i=1,n
      read(*,*)x(i,:),y(i),w(i)
    end do
    do i=1,m
      read(*,*)q(i,:),truth(i)
    end do
    do i=1,patterns
      read(*,*)qw(:,i)
    end do
    if(fixed/=0)then
      allocate(prior(k));read(*,*)prior
      gaussian%priors=prior;categorical%class_prior=prior;deallocate(prior)
    end if
    if(control==1)gaussian%var_smoothing=0
    categorical%alpha=1;if(control/=0)categorical%alpha=0
    categorical%min_categories=4
    steps=1;if(stream/=0)steps=3
    do s=1,steps
      first=(s-1)*n/steps+1;last=s*n/steps
      if(kind==0)then
        if(stream==0)then
          if(weighted/=0)then
            call gaussian%fit(x,y,w)
          else
            call gaussian%fit(x,y)
          end if
        else
          if(weighted/=0)then
            call gaussian%partial_fit(x(first:last,:),y(first:last),classes,w(first:last))
          else
            call gaussian%partial_fit(x(first:last,:),y(first:last),classes)
          end if
        end if
        saved=gaussian%class_count_;pred=gaussian%predict(q);ordinary=gaussian%score(q,truth)
        do i=1,patterns
          scores(i)=gaussian%score(q,truth,qw(:,i))
        end do
        call require(all(gaussian%class_count_==saved),'Gaussian score changed class counts')
        classes=gaussian%classes_
      else
        if(stream==0)then
          if(weighted/=0)then
            call categorical%fit(x,y,w)
          else
            call categorical%fit(x,y)
          end if
        else
          if(weighted/=0)then
            call categorical%partial_fit(x(first:last,:),y(first:last),classes,w(first:last))
          else
            call categorical%partial_fit(x(first:last,:),y(first:last),classes)
          end if
        end if
        saved=categorical%class_count_;pred=categorical%predict(q);ordinary=categorical%score(q,truth)
        do i=1,patterns
          scores(i)=categorical%score(q,truth,qw(:,i))
        end do
        call require(all(categorical%class_count_==saved),'Categorical score changed class counts')
        classes=categorical%classes_
      end if
      print *,'BEGIN',c,s
      call emit('classes',real(classes,dp));call emit('prediction',real(pred,dp))
      call emit('features',[real(p,dp)]);call emit('unweighted',[ordinary]);call emit('weighted',scores)
      print *,'END'
    end do
    deallocate(x,q,w,y,truth,classes,qw,scores)
  end do
contains
  subroutine emit(name,values)
    character(*),intent(in)::name
    real(dp),intent(in)::values(:)
    print *,name,size(values)
    write(*,'(*(es26.17e3,1x))')values
  end subroutine
end program
