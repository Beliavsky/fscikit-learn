program reference_svc_probability_driver
 use sklearn_common,only:dp
 use sklearn_svm,only:svc
 use sklearn_sparse,only:csr_from_dense
 implicit none
 type(svc)::model
 real(dp),allocatable::x(:,:),query(:,:),w(:),cw(:),probs(:,:),logs(:,:),decisions(:,:)
 integer,allocatable::y(:),prediction(:)
 integer::u,v,n,p,nq,k,seed,sparse,balanced,cap,i,cases,case_id
 character(512)::input_file,output_file
 character(16)::kernel
 real(dp)::gamma,c,tol
 call get_command_argument(1,input_file);call get_command_argument(2,output_file)
 open(newunit=u,file=trim(input_file),status='old');open(newunit=v,file=trim(output_file),status='replace')
 read(u,*)cases
 do case_id=1,cases
  read(u,*)n,p,nq,k,seed,sparse,balanced,cap,kernel,gamma,c,tol
  allocate(x(n,p),query(nq,p),y(n),w(n),cw(k))
  read(u,*)x;read(u,*)y;read(u,*)w;read(u,*)cw;read(u,*)query
  model=svc();model%probability=.true.;model%random_state=seed;model%kernel=kernel
  model%gamma=gamma;model%c=c;model%tol=tol;model%max_iter=cap;model%class_weight_balanced=balanced==1
  if(sparse==1)then
   if(balanced==2)then
    call model%fit(csr_from_dense(x),y,w,cw)
   else
    call model%fit(csr_from_dense(x),y,w)
   end if
   probs=model%predict_proba(csr_from_dense(query));logs=model%predict_log_proba(csr_from_dense(query))
   decisions=model%decision_function(csr_from_dense(query));prediction=model%predict(csr_from_dense(query))
  else
   if(balanced==2)then
    call model%fit(x,y,w,cw)
   else
    call model%fit(x,y,w)
   end if
   probs=model%predict_proba(query);logs=model%predict_log_proba(query)
   decisions=model%decision_function(query);prediction=model%predict(query)
  end if
  write(v,*)case_id,model%fit_status_,model%n_iter_,model%gamma_
  write(v,*)model%probA_;write(v,*)model%probB_;write(v,*)probs;write(v,*)logs;write(v,*)decisions
  write(v,*)prediction
  deallocate(x,query,y,w,cw)
 end do
 close(u);close(v)
end program
