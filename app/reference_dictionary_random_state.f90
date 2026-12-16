program reference_dictionary_random_state
  use sklearn_common,only:dp
  use sklearn_dictionary,only:dictionary_learning,sparse_pca,dict_learning,dictionary_learning_result
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(dictionary_learning)::dict
  type(sparse_pca)::pca
  type(dictionary_learning_result)::result
  type(legacy_random_state),target::rng
  integer(int64)::seed,bits
  integer::n,p,k,mode,limit,borrowed,cache,init,pd,pc,action,i,j,iteration,nevents
  real(dp)::alpha,normal,uniform
  real(dp),allocatable::x(:,:),q(:,:),u(:,:),v(:,:),code(:,:),z(:,:),events(:,:)
  character(4)::method
  character(16)::prefix
  read(*,*)n,p,k,mode,limit,seed,borrowed,cache,init,pd,pc,action,method,alpha
  allocate(x(n,p),q(3,p),u(n,k),v(k,p),events(5,max(1,limit)))
  read(*,*)x;read(*,*)q;read(*,*)u;read(*,*)v
  call seed_legacy_uint32(rng,seed)
  if(cache/=0)normal=rng%normal()
  dict%n_components=k;dict%alpha=alpha;dict%max_iter=limit;dict%tol=0
  dict%fit_algorithm=method;dict%transform_algorithm='lasso_'//trim(method);dict%transform_alpha=alpha
  dict%positive_dict=pd/=0;dict%positive_code=pc/=0;dict%random_state=7
  if(borrowed/=0)dict%random_state=-1
  if(btest(init,0))dict%dict_init=v
  if(btest(init,1))dict%code_init=u
  if(action>=0)dict%callback=>callback
  pca%n_components=k;pca%alpha=alpha;pca%max_iter=limit;pca%tol=0;pca%method=method;pca%random_state=dict%random_state
  if(btest(init,0))pca%v_init=v
  if(btest(init,1))pca%u_init=u
  do iteration=1,3
    write(prefix,'(i0,a)')iteration,'_';nevents=0
    if(mode==0)then
      if(borrowed/=0)then
        result=dict_learning(x,k,alpha,max_iter=limit,tol=0._dp,method=method,dict_init=dict%dict_init, &
          code_init=dict%code_init,callback=dict%callback,random_state=rng,positive_dict=pd/=0,positive_code=pc/=0)
      else
        result=dict_learning(x,k,alpha,max_iter=limit,tol=0._dp,method=method,dict_init=dict%dict_init, &
          code_init=dict%code_init,callback=dict%callback,random_state=7,positive_dict=pd/=0,positive_code=pc/=0)
      end if
      call matrix('code',result%code);call matrix('components',result%dictionary)
      call vector('errors',result%errors);call vector('meta',[real(result%n_iter,dp),real(k,dp)])
    else if(mode<=2)then
      if(mode==1)then
        code=dict%fit_transform(x,random_state=stream());call matrix('code',code)
      else
        call dict%fit(x,random_state=stream())
      end if
      call matrix('components',dict%components_);call vector('errors',dict%error_)
      call vector('meta',[real(dict%n_iter_,dp),real(dict%n_features_in_,dp)])
      z=dict%transform(q);call matrix('query',z)
    else
      if(mode==3)then
        code=pca%fit_transform(x,random_state=stream());call matrix('code',code)
      else
        call pca%fit(x,random_state=stream())
      end if
      call matrix('components',pca%components_);call vector('errors',pca%error_);call vector('mean',pca%mean_)
      call vector('meta',[real(pca%n_iter_,dp),real(pca%n_components_,dp),real(pca%n_features_in_,dp)])
      z=pca%transform(q);call matrix('query',z);call matrix('inverse',pca%inverse_transform(z))
    end if
    call matrix('events',events(:,:nevents))
    do j=1,3
      normal=rng%normal();uniform=rng%uniform();bits=rng%raw_uint32()
      call vector('tail'//achar(48+j),[normal,uniform,real(bits,dp)])
    end do
  end do
contains
  function stream()result(ptr)
    type(legacy_random_state),pointer::ptr
    ptr=>null();if(borrowed/=0)ptr=>rng
  end function
  subroutine callback(step,c,d,e)
    integer,intent(in)::step
    real(dp),intent(inout)::c(:,:),d(:,:),e(:)
    if(action==1.and.step==0)then
      d=.99_dp*d;e(1)=1.001_dp*e(1)
    end if
    nevents=nevents+1;events(:,nevents)=[real(step,dp),e(size(e)),sum(c),sum(d),sum(e)]
  end subroutine
  subroutine matrix(name,a)
    character(*),intent(in)::name
    real(dp),intent(in)::a(:,:)
    call vector(name,reshape(a,[size(a)]))
  end subroutine
  subroutine vector(name,a)
    character(*),intent(in)::name
    real(dp),intent(in)::a(:)
    print '(a,1x,*(es26.17e3,1x))',trim(prefix)//name,a
  end subroutine
end program
