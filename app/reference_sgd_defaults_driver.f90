program reference_sgd_defaults_driver
 use sklearn_common,only:dp
 use sklearn_sgd,only:sgd_regressor,sgd_classifier
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(sgd_regressor)::r
 type(sgd_classifier)::c
 type(csr_matrix)::s,a,b,sq
 real(dp),allocatable::x(:,:),yr(:),w(:),q(:,:),coef(:,:),bias(:),pred(:),decision(:,:),prob(:,:)
 integer,allocatable::yi(:),classes(:)
 integer::u,v,total,id,n,d,m,family,seed,weighted,storage,mode,k,h,niter
 real(dp)::clock
 character(512)::input,output
 call get_command_argument(1,input);call get_command_argument(2,output)
 open(newunit=u,file=trim(input),status='old');open(newunit=v,file=trim(output),status='replace')
 read(u,*)total
 do id=1,total
  read(u,*)n,d,m,family,seed,weighted,storage,mode,k
  allocate(x(n,d),yr(n),yi(n),w(n),q(m,d),classes(k))
  read(u,*)x;read(u,*)yr;read(u,*)yi;read(u,*)w;read(u,*)q;read(u,*)classes
  r=sgd_regressor();c=sgd_classifier();r%random_state=seed;c%random_state=seed
  r%warm_start=mode==2;c%warm_start=mode==2
  select case(family)
  case(2);c%loss='log_loss'
  case(3);c%loss='modified_huber'
  case(4);c%learning_rate='invscaling'
  case(5);c%learning_rate='constant'
  case(6);c%learning_rate='adaptive'
  case(7);r%learning_rate='constant'
  case(8);c%learning_rate='invscaling';c%eta0=.03_dp
  end select
  h=n/2;s=csr_from_dense(x);a=csr_from_dense(x(:h,:));b=csr_from_dense(x(h+1:,:));sq=csr_from_dense(q)
  if(family==0.or.family==7)then
   call train_regression()
   coef=reshape(r%coef_,[1,d]);bias=[r%intercept_];pred=r%predict(q);decision=reshape(pred,[m,1]);allocate(prob(m,0))
   if(storage==1)then
    pred=r%predict(sq);decision=reshape(pred,[m,1])
   endif
   niter=r%n_iter_;clock=r%t_;deallocate(classes);allocate(classes(0))
  else
   call train_classification()
   coef=c%coef_;bias=c%intercept_;pred=real(c%predict(q),dp);decision=c%decision_function(q)
   if(storage==1)then
    pred=real(c%predict(sq),dp);decision=c%decision_function(sq)
   endif
   if(family==2.or.family==3)then
    if(storage==1)then
     prob=c%predict_proba(sq)
    else
     prob=c%predict_proba(q)
    endif
   else
    allocate(prob(m,0))
   endif
   niter=c%n_iter_;clock=c%t_
  endif
  write(v,*)id,size(coef,1),size(classes),niter,clock
  write(v,*)coef;write(v,*)bias;write(v,*)classes;write(v,*)pred;write(v,*)decision;write(v,*)prob
  deallocate(x,yr,yi,w,q,classes,coef,bias,pred,decision,prob)
 enddo
 close(u);close(v)
contains
 subroutine train_regression()
  if(mode==1)then
   if(storage==0)then
    if(weighted==1)then
     call r%partial_fit(x(:h,:),yr(:h),w(:h));call r%partial_fit(x(h+1:,:),yr(h+1:),w(h+1:))
    else
     call r%partial_fit(x(:h,:),yr(:h));call r%partial_fit(x(h+1:,:),yr(h+1:))
    endif
   else
    if(weighted==1)then
     call r%partial_fit(a,yr(:h),w(:h));call r%partial_fit(b,yr(h+1:),w(h+1:))
    else
     call r%partial_fit(a,yr(:h));call r%partial_fit(b,yr(h+1:))
    endif
   endif
  else
   do h=1,merge(2,1,mode==2)
    if(storage==0)then
     if(weighted==1)then
      call r%fit(x,yr,w)
     else
      call r%fit(x,yr)
     endif
    else
     if(weighted==1)then
      call r%fit(s,yr,w)
     else
      call r%fit(s,yr)
     endif
    endif
   enddo
  endif
 end subroutine
 subroutine train_classification()
  if(mode==1)then
   if(storage==0)then
    if(weighted==1)then
     call c%partial_fit(x(:h,:),yi(:h),classes,w(:h));call c%partial_fit(x(h+1:,:),yi(h+1:),sample_weight=w(h+1:))
    else
     call c%partial_fit(x(:h,:),yi(:h),classes);call c%partial_fit(x(h+1:,:),yi(h+1:))
    endif
   else
    if(weighted==1)then
     call c%partial_fit(a,yi(:h),classes,w(:h));call c%partial_fit(b,yi(h+1:),sample_weight=w(h+1:))
    else
     call c%partial_fit(a,yi(:h),classes);call c%partial_fit(b,yi(h+1:))
    endif
   endif
  else
   do h=1,merge(2,1,mode==2)
    if(storage==0)then
     if(weighted==1)then
      call c%fit(x,yi,w)
     else
      call c%fit(x,yi)
     endif
    else
     if(weighted==1)then
      call c%fit(s,yi,w)
     else
      call c%fit(s,yi)
     endif
    endif
   enddo
  endif
 end subroutine
end program
